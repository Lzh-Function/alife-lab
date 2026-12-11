"""Unit tests for LongHorizonWatcher detectors, cooldown/caps, and 2000-tick flatness (ADR 0061)."""

from __future__ import annotations

import asyncio
import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from alife_lab.execution.executors import FakeExecutor
from alife_lab.service.catalog import load_presets
from alife_lab.service.controller import Controller
from alife_lab.service.settings import load_settings
from alife_lab.service.watcher import LongHorizonWatcher
from alife_lab.substrates import get_adapter
from alife_lab.substrates.civilization_world.structures import MAX_CHRONICLE

ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT / "configs"


def _make_controller(tmp_path: Path) -> Controller:
    settings = replace(
        load_settings(),
        runs_root=tmp_path / "runs",
        home=tmp_path / "home",
        configs_dir=CONFIGS_DIR,
        frontend_dist=tmp_path / "no_dist",
    )
    return Controller(settings, FakeExecutor())


def _serialized_npz_size(payload: dict[str, Any]) -> int:
    buf = io.BytesIO()
    arrays = payload.get("arrays") or {}
    np.savez_compressed(buf, **arrays)
    return len(buf.getvalue())


def test_watcher_all_six_detectors_cooldown_and_milestone_cap(tmp_path: Path) -> None:
    """Verify all 6 watcher detectors, per-kind cooldown, milestone cap, and checkpoint linking."""

    async def _run() -> None:
        ctl = _make_controller(tmp_path)
        try:
            run = ctl.create_run(
                ctl.presets["civilization_world_polities"].spec,
                "local_endless",
                label="Watcher Unit Test",
            )
            rid = run["id"]

            # Attach a fake live job handle to record milestone checkpoint commands
            sent_cmds: list[dict[str, Any]] = []

            class _FakeConn:
                def send(self, msg: dict[str, Any]) -> None:
                    sent_cmds.append(msg)

            ctl.jobs[rid] = SimpleNamespace(  # type: ignore[assignment]
                finished=False,
                handle=SimpleNamespace(conn=_FakeConn()),
            )

            watcher = LongHorizonWatcher(
                ctl,
                cooldown_ticks=50,
                milestone_cooldown_ticks=50,
                max_milestones_per_run=3,
            )

            # Warm up 26 steady ticks (populates rolling pop, polity warmup >= 20, anomaly >= 25)
            warmup_rows = [
                {
                    "tick": t,
                    "values": {
                        "population": 100.0,
                        "era": 1.0,
                        "ruin_rediscoveries": 0.0,
                        "improvement_depth": 1.0,
                        "polity_count": 1.0,
                        "cultural_polarization": 0.10,
                        "brain_synchrony": 0.02 + (0.001 if t % 2 == 0 else -0.001),
                    },
                }
                for t in range(1, 27)
            ]
            assert watcher.observe_metrics(rid, "civilization_world", warmup_rows) == []

            # Trigger all 6 detectors across spaced ticks (>50 ticks apart) to test milestone cap
            events_rows = [
                # 1. population_collapse at tick 30 (100 -> 55, drop 45% >= 40%)
                {"tick": 30, "values": {"population": 55.0}},
                # Immediate duplicate at tick 35 -> must be suppressed by 50-tick cooldown
                {"tick": 35, "values": {"population": 40.0}},
                # 2. era_transition at tick 90 (era 1 -> 2)
                {"tick": 90, "values": {"era": 2.0}},
                # Duplicate era_transition at tick 100 -> suppressed by cooldown
                {"tick": 100, "values": {"era": 3.0}},
                # 3. ruin_rediscovery at tick 150 (0 -> 1)
                {"tick": 150, "values": {"ruin_rediscoveries": 1.0}},
                # 4. tech_leap at tick 210 (improvement_depth 1 -> 3, jump +2)
                {"tick": 210, "values": {"improvement_depth": 3.0}},
                # 5. polity_shift at tick 270 (polity_count 1 -> 3, delta +2)
                {"tick": 270, "values": {"polity_count": 3.0}},
                # 6. metric_anomaly at tick 330 (brain_synchrony 0.02 -> 0.50, z >> 4)
                {"tick": 330, "values": {"brain_synchrony": 0.50}},
                # After cooldown expires: another era_transition at tick 390 -> fires!
                {"tick": 390, "values": {"era": 4.0}},
            ]
            alerts = watcher.observe_metrics(rid, "civilization_world", events_rows)
            kinds = [a["kind"] for a in alerts]
            assert kinds == [
                "population_collapse",
                "era_transition",
                "ruin_rediscovery",
                "tech_leap",
                "polity_shift",
                "metric_anomaly",
                "era_transition",
            ]

            by_kind = {a["kind"]: a for a in alerts}
            assert by_kind["population_collapse"]["severity"] == "warn"
            assert by_kind["population_collapse"]["suggested_template_id"] == "civ_norms_altruism"
            assert by_kind["era_transition"]["suggested_template_id"] == "civ_roads_corridors"
            assert by_kind["ruin_rediscovery"]["suggested_template_id"] == "civ_ruins_renaissance"
            assert by_kind["tech_leap"]["suggested_template_id"] == "civ_norms_altruism"
            assert by_kind["polity_shift"]["suggested_template_id"] == "civ_symbols_polarization"
            assert by_kind["metric_anomaly"]["severity"] == "warn"
            assert by_kind["metric_anomaly"]["metric"] == "brain_synchrony"
            assert by_kind["metric_anomaly"]["suggested_template_id"] == "civ_connectome_synchrony"

            # Milestone cap (max_milestones_per_run=3) must clamp 7 spaced alerts to 3 bookmarks
            assert len(sent_cmds) == 3
            assert all(
                c["kind"] == "checkpoint" and c["payload"] == {"reason": "milestone"}
                for c in sent_cmds
            )

            # Checkpoint linking: periodic must NOT link; milestone links alerts near that tick
            watcher.on_checkpoint(rid, "ckpt_periodic_1", 30, "periodic")
            listed0 = watcher.list_alerts(rid)
            assert all(a["checkpoint_id"] is None for a in listed0)

            watcher.on_checkpoint(rid, "ckpt_milestone_30", 30, "milestone")
            listed1 = {a["tick"]: a for a in watcher.list_alerts(rid)}
            assert listed1[30]["checkpoint_id"] == "ckpt_milestone_30"
            assert listed1[390]["checkpoint_id"] is None

            ctl.jobs.pop(rid, None)
        finally:
            await ctl.shutdown()

    asyncio.run(_run())


def test_endless_long_horizon_flatness_2000_ticks() -> None:
    """Run civilization_world_endless for 2,000 ticks and verify O(1) memory, checkpoint, ledger."""
    presets = load_presets(CONFIGS_DIR)
    spec = presets["civilization_world_endless"].spec
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)

    early_ckpt_bytes = 0
    max_residual = 0.0
    max_registry = 0
    max_chronicle = 0

    for tick in range(1, 2001):
        state = ad.step(state, spec)
        if tick % 400 == 0:
            m = ad.metrics(state, spec)
            max_residual = max(max_residual, float(m["resource_ledger_residual"]))
            max_registry = max(max_registry, len(state.registry.procedures))
            max_chronicle = max(max_chronicle, len(state.chronicle))
            if tick == 400:
                early_ckpt_bytes = _serialized_npz_size(ad.serialize_state(state))

    late_payload = ad.serialize_state(state)
    late_ckpt_bytes = _serialized_npz_size(late_payload)

    assert early_ckpt_bytes > 0
    assert late_ckpt_bytes <= 2.0 * early_ckpt_bytes
    assert max_chronicle <= MAX_CHRONICLE
    assert max_registry < 1500
    assert max_residual < 1e-6

    restored = ad.deserialize_state(late_payload, spec)
    assert ad.state_distance(state, restored)["exact_equal"] is True
