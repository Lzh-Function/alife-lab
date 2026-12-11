"""Unit tests for the browser-operated Autonomous Research Agent Loop (ADR 0060)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from alife_lab.execution.executors import FakeExecutor
from alife_lab.service.catalog import load_presets
from alife_lab.service.controller import Controller, ControllerError
from alife_lab.service.research_agent import VALID_DIRECTIONS, list_templates
from alife_lab.service.settings import load_settings
from alife_lab.substrates import get_manifest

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


async def _wait_terminal(ctl: Controller, cid: str, timeout: float = 45.0) -> dict[str, object]:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        detail = ctl.research_agent.get_campaign(cid)
        if detail["status"] not in ("queued", "running"):
            return detail
        await asyncio.sleep(0.05)
    raise AssertionError(f"campaign {cid} did not finish within {timeout}s")


def test_builtin_templates_reference_valid_presets_metrics_and_interventions() -> None:
    """All 8 built-in templates must reference valid presets, metrics, and interventions."""
    templates = list_templates()
    ids = [t["id"] for t in templates]
    assert ids == [
        "civ_norms_altruism",
        "civ_symbols_polarization",
        "civ_connectome_synchrony",
        "civ_roads_corridors",
        "civ_ruins_renaissance",
        "civ_neuro_polities_survival",
        "cultural_division_of_labor",
        "civ_null_sanity_check",
    ]
    presets = load_presets(CONFIGS_DIR)
    for tpl in templates:
        assert tpl["treatment_preset_id"] in presets
        assert tpl["control_preset_id"] in presets
        t_sub = presets[tpl["treatment_preset_id"]].spec.experiment.substrate
        c_sub = presets[tpl["control_preset_id"]].spec.experiment.substrate
        assert t_sub == c_sub == tpl["substrate"]

        manifest = get_manifest(t_sub)
        metric_ids = {m.id for m in manifest.metrics}
        assert tpl["primary_metric"] in metric_ids
        for sm in tpl["secondary_metrics"]:
            assert sm in metric_ids
        assert tpl["expected_direction"] in VALID_DIRECTIONS
        if tpl["intervention_kind"] is not None:
            assert tpl["intervention_kind"] in manifest.capabilities.intervention_types
        assert len(tpl["default_seeds"]) >= 2
        assert tpl["default_horizon"] >= 20

    null_tpl = next(t for t in templates if t["id"] == "civ_null_sanity_check")
    assert null_tpl["is_null_control"] is True
    assert null_tpl["treatment_preset_id"] == null_tpl["control_preset_id"]


def test_budget_guardrails_and_walltime_exceeded(tmp_path: Path) -> None:
    """Budget validation rejects invalid requests and enforces max_walltime_seconds cleanly."""

    async def _run() -> None:
        ctl = _make_controller(tmp_path)
        try:
            with pytest.raises(ControllerError, match="seeds"):
                await ctl.research_agent.create_campaign(
                    template_id="civ_null_sanity_check",
                    seeds=[101],
                    horizon_ticks=40,
                )
            with pytest.raises(ControllerError, match="seeds"):
                await ctl.research_agent.create_campaign(
                    template_id="civ_null_sanity_check",
                    seeds=[101, 101],
                    horizon_ticks=40,
                )
            with pytest.raises(ControllerError, match="horizon_ticks"):
                await ctl.research_agent.create_campaign(
                    template_id="civ_null_sanity_check",
                    seeds=[101, 102],
                    horizon_ticks=10,
                )
            with pytest.raises(ControllerError, match="max_runs"):
                await ctl.research_agent.create_campaign(
                    template_id="civ_symbols_polarization",
                    seeds=[101, 102, 103],
                    horizon_ticks=40,
                    include_causal_intervention=True,
                    max_runs=6,
                )
            with pytest.raises(ControllerError, match="unknown research template"):
                await ctl.research_agent.create_campaign(template_id="nonexistent_template")
            with pytest.raises(ControllerError, match="primary_metric"):
                await ctl.research_agent.create_campaign(
                    treatment_preset_id="civilization_world_polities",
                    control_preset_id="civilization_world_no_norms",
                    primary_metric="not_a_real_metric",
                    seeds=[101, 102],
                    horizon_ticks=40,
                )

            # Walltime guardrail must cleanly halt with status == "budget_exceeded"
            created = await ctl.research_agent.create_campaign(
                template_id="civ_symbols_polarization",
                seeds=[101, 102],
                horizon_ticks=160,
                include_causal_intervention=False,
                max_walltime_seconds=0.005,
            )
            finished = await _wait_terminal(ctl, str(created["id"]))
            assert finished["status"] == "budget_exceeded"
            assert finished["error"] is not None
            assert "walltime" in str(finished["error"]).lower()
        finally:
            await ctl.shutdown()

    asyncio.run(_run())


def test_anti_false_positive_null_campaign_registers_rejected_discovery(tmp_path: Path) -> None:
    """Null sanity check must produce verdict='rejected', E1, and register in DiscoveryLedger."""

    async def _run() -> None:
        ctl = _make_controller(tmp_path)
        try:
            created = await ctl.research_agent.create_campaign(
                template_id="civ_null_sanity_check",
                seeds=[101, 102],
                horizon_ticks=40,
                include_causal_intervention=False,
            )
            detail = await _wait_terminal(ctl, str(created["id"]))
            assert detail["status"] == "completed"
            assert detail["verdict"] == "rejected"
            assert detail["evidence_level"] == "E1"
            assert detail["progress_done"] == 4
            assert detail["progress_total"] == 4

            report = detail["report"]
            assert isinstance(report, dict)
            assert report["observations"]
            assert report["limitations"]
            assert report["next_experiment"]
            assert report["stats"]["conservation_max_residual"] < 1e-8

            did = detail["discovery_id"]
            assert isinstance(did, str) and did
            disc = ctl.discoveries.get(did)
            assert disc["status"] == "rejected"
            assert disc["evidence_level"] == "E1"
            assert disc["claim_kind"] == "autonomous_hypothesis"
            rec = ctl.discoveries.record(did)
            assert rec["discovery"]["status"] == "rejected"
            assert rec["discovery"]["evidence_level"] == "E1"
        finally:
            await ctl.shutdown()

    asyncio.run(_run())


def test_causal_e3_validation_and_discovery_ledger_link(tmp_path: Path) -> None:
    """Treatment vs control + midpoint causal intervention produces E3 validation & ledger entry."""

    async def _run() -> None:
        ctl = _make_controller(tmp_path)
        try:
            created = await ctl.research_agent.create_campaign(
                template_id="civ_symbols_polarization",
                seeds=[101, 102, 103],
                horizon_ticks=80,
                include_causal_intervention=True,
            )
            detail = await _wait_terminal(ctl, str(created["id"]))
            assert detail["status"] == "completed"
            assert detail["verdict"] == "validated"
            assert detail["evidence_level"] == "E3"
            assert detail["progress_done"] == 9
            assert detail["progress_total"] == 9

            trials = detail["trials"]
            assert isinstance(trials, list) and len(trials) == 9
            arms = [t["arm"] for t in trials]
            assert arms.count("treatment") == 3
            assert arms.count("control") == 3
            assert arms.count("intervention") == 3
            for tr in trials:
                assert tr["status"] == "completed"
                assert tr["conservation_residual"] < 1e-8
                if tr["arm"] == "intervention":
                    assert tr["intervention_tick"] == 40
                    assert tr["intervention_kind"] == "shuffle_symbols"

            report = detail["report"]
            assert isinstance(report, dict)
            t_vs_c = report["stats"]["treatment_vs_control"]
            t_vs_i = report["stats"]["treatment_vs_intervention"]
            assert t_vs_c["passed"] is True
            assert t_vs_c["cliffs_delta"] > 0.5
            assert t_vs_c["p_value"] is not None
            assert t_vs_i["passed"] is True
            assert t_vs_i["cliffs_delta"] > 0.33
            assert report["stats"]["conservation_max_residual"] < 1e-8
            assert report["observations"]
            assert report["limitations"]
            assert report["next_experiment"]

            did = detail["discovery_id"]
            assert isinstance(did, str) and did
            disc = ctl.discoveries.get(did)
            assert disc["status"] == "validated"
            assert disc["evidence_level"] == "E3"
            rec = ctl.discoveries.record(did)
            assert rec["discovery"]["id"] == did
            assert rec["discovery"]["evidence_level"] == "E3"
        finally:
            await ctl.shutdown()

    asyncio.run(_run())
