"""End-to-end REST API tests for civilization_world, endless mode (max_steps=0),
Unicode run names, and rolling periodic checkpoint retention."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from alife_lab.api.app import create_app
from alife_lab.execution.executors import FakeExecutor
from alife_lab.service.settings import load_settings

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "fixture"
H = {"X-ALife-Token": TOKEN}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = replace(
        load_settings(),
        runs_root=tmp_path / "runs",
        home=tmp_path / "home",
        configs_dir=ROOT / "configs",
        frontend_dist=tmp_path / "no_dist",
    )
    app = create_app(settings, FakeExecutor(), TOKEN, port=8000, extra_hosts=("testserver",))
    with TestClient(app) as c:
        yield c


def data(resp: Any) -> Any:
    assert resp.status_code < 400, resp.text
    body = resp.json()
    assert body["api_version"] == "v1"
    return body["data"]


def wait_state(client: TestClient, rid: str, state: str, timeout: float = 10.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        run = data(client.get(f"/api/v1/experiments/{rid}"))
        if run["state"] == state:
            return run
        time.sleep(0.02)
    raise AssertionError(f"state {state} not reached (got {run['state']})")


def test_civilization_world_endless_api_lifecycle_and_unicode_name(client: TestClient) -> None:
    presets = {p["id"]: p for p in data(client.get("/api/v1/presets"))}
    assert "civilization_world_endless" in presets
    assert "civilization_world_no_ruins" in presets
    assert "civilization_world_no_roads" in presets
    assert "civilization_world_stationary_climate" in presets
    assert "civilization_world_no_culture" in presets

    profiles = {p["id"]: p for p in data(client.get("/api/v1/execution-profiles"))}
    assert "local_endless" in profiles
    assert profiles["local_endless"]["implemented"] is True

    # Launch with Japanese Unicode name, max_steps=0 (endless), and local_endless profile
    run = data(
        client.post(
            "/api/v1/experiments",
            headers=H,
            json={
                "preset_id": "civilization_world_endless",
                "profile_id": "local_endless",
                "overrides": {
                    "name": "無制限・文明世界テスト",
                    "runner": {"max_steps": 0, "checkpoint_interval": 10},
                },
                "ticks_per_second": 0,
                "auto_start": True,
                "start_paused": True,
            },
        )
    )
    rid = run["id"]
    assert run["name"] == "無制限・文明世界テスト"
    assert run["substrate"] == "civilization_world"
    assert run["profile_id"] == "local_endless"
    wait_state(client, rid, "paused")

    # Step 25 ticks while paused and confirm run does NOT terminate at max_steps=0
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 25}))
    end = time.time() + 10.0
    while time.time() < end:
        info = data(client.get(f"/api/v1/experiments/{rid}"))
        if info["clock"]["value"] >= 25:
            break
        time.sleep(0.02)
    info = data(client.get(f"/api/v1/experiments/{rid}"))
    assert info["clock"]["value"] >= 25
    assert info["state"] == "paused"

    # Inspect civilization world overview & nearest citizen
    insp = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert insp["substrate"] == "civilization_world"
    assert insp["era"] == 1
    assert "climate" in insp and "chronicle" in insp and "civ_agent" in insp
    assert max(insp["ledger_residuals"].values()) < 1e-8

    # Live causal intervention: trigger climate shift to ice_age
    iv = data(
        client.post(
            f"/api/v1/experiments/{rid}/interventions",
            headers={**H, "Idempotency-Key": str(uuid.uuid4())},
            json={
                "kind": "trigger_climate_shift",
                "payload": {"epoch": "ice_age"},
                "requested_clock": info["clock"]["value"],
            },
        )
    )
    assert iv["status"] in ("accepted", "applied")
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 1}))
    time.sleep(0.1)
    insp2 = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert insp2["climate"]["epoch"] == "ice_age"

    # Fork from endless run (max_steps=0 must allow forking at any tick!)
    forked = data(
        client.post(
            f"/api/v1/experiments/{rid}/fork",
            headers={**H, "Idempotency-Key": str(uuid.uuid4())},
            json={"tick": 10, "auto_start": True, "start_paused": True},
        )
    )
    assert forked["parent_run_id"] == rid
    wait_state(client, forked["id"], "paused")

    # Cleanly stop both runs
    client.post(f"/api/v1/experiments/{rid}/stop", headers=H)
    client.post(f"/api/v1/experiments/{forked['id']}/stop", headers=H)


def test_rolling_checkpoint_retention_prunes_old_periodic_only(
    client: TestClient,
) -> None:
    """Verify local_endless (retention=12) keeps initial, manual, and latest 12 periodic."""
    run = data(
        client.post(
            "/api/v1/experiments",
            headers=H,
            json={
                "preset_id": "civilization_world_endless",
                "profile_id": "local_endless",
                "overrides": {
                    "name": "Retention Test",
                    "runner": {"max_steps": 0, "checkpoint_interval": 2},
                },
                "ticks_per_second": 0,
                "auto_start": True,
                "start_paused": True,
            },
        )
    )
    rid = run["id"]
    wait_state(client, rid, "paused")

    # Save a manual checkpoint at tick 0 -> must NEVER be pruned
    data(client.post(f"/api/v1/experiments/{rid}/checkpoints", headers=H))
    time.sleep(0.15)

    # Advance 32 ticks -> 16 periodic saves (2..32); retention=12 prunes 2, 4, 6, 8
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 32}))
    end = time.time() + 10.0
    while time.time() < end:
        info = data(client.get(f"/api/v1/experiments/{rid}"))
        if info["clock"]["value"] >= 32:
            break
        time.sleep(0.02)
    time.sleep(0.2)

    ckpts = data(client.get(f"/api/v1/experiments/{rid}/checkpoints"))
    reasons = [c["reason"] for c in ckpts]
    periodic = [c for c in ckpts if c["reason"] == "periodic"]

    assert "initial" in reasons
    assert "manual" in reasons
    assert len(periodic) == 12
    assert sorted(c["simulation_clock"] for c in periodic) == list(range(10, 34, 2))

    client.post(f"/api/v1/experiments/{rid}/stop", headers=H)


def test_connectome_civilization_api_inspect_and_shuffle_wiring(client: TestClient) -> None:
    """Verify connectome-hybrid presets, brain telemetry inspect, and live shuffle_wiring."""
    presets = {p["id"]: p for p in data(client.get("/api/v1/presets"))}
    assert "civilization_world_connectome_fly" in presets
    assert "civilization_world_connectome_worm" in presets
    assert "civilization_world_connectome_shuffled" in presets

    run = data(
        client.post(
            "/api/v1/experiments",
            headers=H,
            json={
                "preset_id": "civilization_world_connectome_worm",
                "profile_id": "local_endless",
                "overrides": {
                    "name": "線虫コネクトーム文明テスト",
                    "runner": {"max_steps": 0, "checkpoint_interval": 20},
                },
                "ticks_per_second": 0,
                "auto_start": True,
                "start_paused": True,
            },
        )
    )
    rid = run["id"]
    wait_state(client, rid, "paused")

    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 12}))
    end = time.time() + 10.0
    while time.time() < end:
        info = data(client.get(f"/api/v1/experiments/{rid}"))
        if info["clock"]["value"] >= 12:
            break
        time.sleep(0.02)

    insp = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert insp["brain"]["controller_kind"] == "connectome_motif"
    assert insp["brain"]["connectome_source"] == "celegans_command"
    assert insp["brain"]["shuffled"] is False
    assert insp["brain"]["gap_edge_count"] > 0
    assert len(insp["brain"]["neuron_names"]) == 16
    assert len(insp["civ_agent"]["brain_v"]) == 16

    iv = data(
        client.post(
            f"/api/v1/experiments/{rid}/interventions",
            headers={**H, "Idempotency-Key": str(uuid.uuid4())},
            json={
                "kind": "shuffle_wiring",
                "payload": {"shuffled": True},
                "requested_clock": 12,
            },
        )
    )
    assert iv["status"] in ("accepted", "applied")
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 2}))
    time.sleep(0.1)

    insp2 = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert insp2["brain"]["shuffled"] is True
    assert any(ev["kind"] == "wiring_shifted" for ev in insp2["chronicle"])

    client.post(f"/api/v1/experiments/{rid}/stop", headers=H)


def test_polities_civilization_api_inspect_and_social_interventions(client: TestClient) -> None:
    """Verify Slice 3 presets, /inspect social telemetry & norms, abolish_norms, shuffle_symbols."""
    presets = {p["id"]: p for p in data(client.get("/api/v1/presets"))}
    assert "civilization_world_polities" in presets
    assert "civilization_world_no_norms" in presets
    assert "civilization_world_random_symbols" in presets

    run = data(
        client.post(
            "/api/v1/experiments",
            headers=H,
            json={
                "preset_id": "civilization_world_polities",
                "profile_id": "local_endless",
                "overrides": {
                    "name": "創発的ポリティ・社会規範テスト",
                    "runner": {"max_steps": 0, "checkpoint_interval": 25},
                },
                "ticks_per_second": 0,
                "auto_start": True,
                "start_paused": True,
            },
        )
    )
    rid = run["id"]
    assert run["name"] == "創発的ポリティ・社会規範テスト"
    assert run["profile_id"] == "local_endless"
    wait_state(client, rid, "paused")

    # Advance 40 ticks so polities cluster and norms diverge
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 40}))
    end = time.time() + 10.0
    while time.time() < end:
        info = data(client.get(f"/api/v1/experiments/{rid}"))
        if info["clock"]["value"] >= 40:
            break
        time.sleep(0.02)
    info = data(client.get(f"/api/v1/experiments/{rid}"))
    assert info["clock"]["value"] >= 40

    insp = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert max(insp["ledger_residuals"].values()) < 1e-8
    social = insp["social"]
    assert social["polities_enabled"] is True
    assert social["norms_enabled"] is True
    assert social["symbols_enabled"] is True
    assert social["polity_count"] >= 1
    assert set(social["mean_norms"].keys()) == {"sharing", "civic", "trust", "sanction"}
    assert len(social["polities"]) >= 1
    first_p = social["polities"][0]
    assert first_p["member_count"] >= 5
    assert first_p["emblem_hex"].startswith("#")
    assert set(first_p["mean_norms"].keys()) == {"sharing", "civic", "trust", "sanction"}

    ag = insp["civ_agent"]
    assert isinstance(ag["polity_id"], int)
    assert set(ag["norms"].keys()) == {"sharing", "civic", "trust", "sanction"}
    if ag["polity_id"] >= 0:
        assert isinstance(ag["emblem_hex"], str) and ag["emblem_hex"].startswith("#")

    # Causal intervention 1: abolish_norms (disable social norms)
    iv1 = data(
        client.post(
            f"/api/v1/experiments/{rid}/interventions",
            headers={**H, "Idempotency-Key": str(uuid.uuid4())},
            json={
                "kind": "abolish_norms",
                "payload": {"enabled": False},
                "requested_clock": info["clock"]["value"],
            },
        )
    )
    assert iv1["status"] in ("accepted", "applied")
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 2}))
    time.sleep(0.1)

    insp2 = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert insp2["social"]["norms_enabled"] is False
    assert insp2["social"]["mean_norms"] == {
        "sharing": 0.5,
        "civic": 0.5,
        "trust": 0.5,
        "sanction": 0.5,
    }
    assert insp2["civ_agent"]["norms"] == {
        "sharing": 0.5,
        "civic": 0.5,
        "trust": 0.5,
        "sanction": 0.5,
    }
    assert any(ev["kind"] == "norms_abolished" for ev in insp2["chronicle"])

    # Causal intervention 2: shuffle_symbols
    iv2 = data(
        client.post(
            f"/api/v1/experiments/{rid}/interventions",
            headers={**H, "Idempotency-Key": str(uuid.uuid4())},
            json={
                "kind": "shuffle_symbols",
                "payload": {},
                "requested_clock": insp2["tick"],
            },
        )
    )
    assert iv2["status"] in ("accepted", "applied")
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 2}))
    time.sleep(0.1)

    insp3 = data(client.get(f"/api/v1/experiments/{rid}/inspect?x=20&y=20"))
    assert any(ev["kind"] == "symbols_shuffled" for ev in insp3["chronicle"])
    assert max(insp3["ledger_residuals"].values()) < 1e-8

    client.post(f"/api/v1/experiments/{rid}/stop", headers=H)
