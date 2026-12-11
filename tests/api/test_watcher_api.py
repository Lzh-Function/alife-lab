"""End-to-end REST API tests for LongHorizonWatcher alerts, protected milestone bookmarks,
and one-click causal investigation (ADR 0061)."""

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


def wait_clock(client: TestClient, rid: str, target: int, timeout: float = 15.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        run = data(client.get(f"/api/v1/experiments/{rid}"))
        if run["clock"]["value"] >= target:
            return run
        time.sleep(0.02)
    raise AssertionError(f"clock {target} not reached")


def wait_campaign(client: TestClient, cid: str, timeout: float = 45.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        c = data(client.get(f"/api/v1/research-agent/campaigns/{cid}"))
        if c["status"] not in ("queued", "running"):
            return c
        time.sleep(0.05)
    raise AssertionError(f"campaign {cid} did not complete in {timeout}s")


def _trigger_live_era_transition(client: TestClient, rid: str, base_tick: int) -> dict[str, Any]:
    """Trigger a genuine era transition on a live civilization_world run via seed_migrants."""
    data(
        client.post(
            f"/api/v1/experiments/{rid}/interventions",
            headers={**H, "Idempotency-Key": str(uuid.uuid4())},
            json={
                "kind": "seed_migrants",
                "payload": {"count": 4, "new_era": True},
                "requested_clock": base_tick,
            },
        )
    )
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 2}))
    wait_clock(client, rid, base_tick + 2)

    end = time.time() + 10.0
    while time.time() < end:
        alerts = data(client.get(f"/api/v1/experiments/{rid}/alerts"))
        found = next((a for a in alerts if a["kind"] == "era_transition"), None)
        if found is not None and found["checkpoint_id"]:
            return found
        time.sleep(0.03)
    raise AssertionError("watcher did not emit era_transition alert with milestone checkpoint")


def test_watcher_api_alerts_ack_and_one_click_investigate(client: TestClient) -> None:
    """Verify live watcher detection, /alerts, /ack (403 guard), and /investigate (Slice 4)."""
    run = data(
        client.post(
            "/api/v1/experiments",
            headers=H,
            json={
                "preset_id": "civilization_world_polities",
                "profile_id": "local_endless",
                "overrides": {
                    "name": "異変検知ウォッチャーAPIテスト",
                    "runner": {"max_steps": 0, "checkpoint_interval": 100},
                },
                "ticks_per_second": 0,
                "auto_start": True,
                "start_paused": True,
            },
        )
    )
    rid = run["id"]
    wait_state(client, rid, "paused")

    # Establish era=1 baseline in watcher, then trigger real era=1 -> 2 transition
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 2}))
    wait_clock(client, rid, 2)
    era_alert = _trigger_live_era_transition(client, rid, base_tick=2)
    era_id = era_alert["id"]
    assert era_alert["prev_value"] == 1.0
    assert era_alert["value"] == 2.0
    assert era_alert["checkpoint_id"] is not None
    assert era_alert["suggested_template_id"] == "civ_roads_corridors"

    # Both per-run and global /alerts endpoints expose the live alert
    run_alerts = data(client.get(f"/api/v1/experiments/{rid}/alerts"))
    assert any(a["id"] == era_id for a in run_alerts)
    all_alerts = data(client.get("/api/v1/alerts"))
    assert any(a["id"] == era_id for a in all_alerts)

    # Ack requires auth token (403 without token), then marks alert acknowledged
    assert client.post(f"/api/v1/experiments/{rid}/alerts/{era_id}/ack").status_code == 403
    acked = data(client.post(f"/api/v1/experiments/{rid}/alerts/{era_id}/ack", headers=H))
    assert acked["id"] == era_id
    assert acked["acknowledged"] is True

    # Investigate requires auth token (403 without token)
    assert (
        client.post(f"/api/v1/experiments/{rid}/alerts/{era_id}/investigate", json={}).status_code
        == 403
    )

    # One-click causal investigation launches a bounded Slice 4 campaign and links campaign_id
    inv_resp = client.post(
        f"/api/v1/experiments/{rid}/alerts/{era_id}/investigate",
        headers=H,
        json={"seeds": [101, 102], "horizon_ticks": 40},
    )
    assert inv_resp.status_code == 201, inv_resp.text
    inv = data(inv_resp)
    alert_updated = inv["alert"]
    campaign = inv["campaign"]
    assert alert_updated["id"] == era_id
    assert alert_updated["acknowledged"] is True
    assert alert_updated["campaign_id"] == campaign["id"]
    assert campaign["template_id"] == "civ_roads_corridors"

    # Wait for the launched Slice 4 campaign to complete cleanly
    finished = wait_campaign(client, campaign["id"])
    assert finished["status"] == "completed"
    assert finished["discovery_id"] is not None

    # Persisted alert still carries campaign_id
    refreshed = {a["id"]: a for a in data(client.get(f"/api/v1/experiments/{rid}/alerts"))}
    assert refreshed[era_id]["campaign_id"] == campaign["id"]

    client.post(f"/api/v1/experiments/{rid}/stop", headers=H)


def test_watcher_milestone_checkpoint_never_pruned_by_rolling_retention(
    client: TestClient,
) -> None:
    """Watcher-triggered milestone checkpoints must survive rolling periodic retention pruning."""
    run = data(
        client.post(
            "/api/v1/experiments",
            headers=H,
            json={
                "preset_id": "civilization_world_endless",
                "profile_id": "local_endless",
                "overrides": {
                    "name": "Milestone Retention Guard Test",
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

    # Step 2 ticks for baseline, then trigger real era transition + automatic milestone bookmark
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 2}))
    wait_clock(client, rid, 2)
    era_alert = _trigger_live_era_transition(client, rid, base_tick=2)
    milestone_id = era_alert["checkpoint_id"]
    assert milestone_id is not None

    # Advance 34 more ticks (to tick 38 -> 19 periodic saves; retention=12 prunes oldest 7)
    data(client.post(f"/api/v1/experiments/{rid}/step", headers=H, json={"count": 34}))
    wait_clock(client, rid, 38)
    time.sleep(0.25)

    ckpts = data(client.get(f"/api/v1/experiments/{rid}/checkpoints"))
    periodic = [c for c in ckpts if c["reason"] == "periodic"]
    periodic_ticks = sorted(c["simulation_clock"] for c in periodic)
    milestones = [c for c in ckpts if c["reason"] == "milestone"]
    reasons = {c["reason"] for c in ckpts}

    assert "initial" in reasons
    # Older unreferenced periodic checkpoints (ticks 6..14) were pruned by retention=12
    assert all(t not in periodic_ticks for t in (6, 8, 10, 12, 14))
    assert all(t in periodic_ticks for t in range(16, 40, 2))
    # Watcher's early milestone checkpoint (tick 4) must NEVER be pruned
    assert any(c["id"] == milestone_id for c in milestones)

    client.post(f"/api/v1/experiments/{rid}/stop", headers=H)
