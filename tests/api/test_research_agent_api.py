"""End-to-end REST API tests for the Autonomous Research Agent Loop (ADR 0060)."""

from __future__ import annotations

import time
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


def wait_campaign(client: TestClient, cid: str, timeout: float = 45.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        c = data(client.get(f"/api/v1/research-agent/campaigns/{cid}"))
        if c["status"] not in ("queued", "running"):
            return c
        time.sleep(0.05)
    raise AssertionError(f"campaign {cid} did not complete in {timeout}s")


def test_research_agent_templates_and_token_guard(client: TestClient) -> None:
    """Templates endpoint returns all 8 templates; mutating POST requires X-ALife-Token."""
    templates = data(client.get("/api/v1/research-agent/templates"))
    assert len(templates) == 8
    ids = {t["id"] for t in templates}
    assert ids == {
        "civ_norms_altruism",
        "civ_symbols_polarization",
        "civ_connectome_synchrony",
        "civ_roads_corridors",
        "civ_ruins_renaissance",
        "civ_neuro_polities_survival",
        "cultural_division_of_labor",
        "civ_null_sanity_check",
    }

    # Missing auth token must be rejected with 403
    unauth = client.post(
        "/api/v1/research-agent/campaigns",
        json={"template_id": "civ_null_sanity_check", "seeds": [101, 102], "horizon_ticks": 40},
    )
    assert unauth.status_code == 403

    # Invalid budget (<2 seeds) must be rejected with 400
    bad = client.post(
        "/api/v1/research-agent/campaigns",
        headers=H,
        json={"template_id": "civ_null_sanity_check", "seeds": [101], "horizon_ticks": 40},
    )
    assert bad.status_code == 400


def test_research_agent_e3_and_null_campaigns_end_to_end(client: TestClient) -> None:
    """Launch E3 causal & null sanity campaigns, verify trials/stats/report/DiscoveryLedger."""
    r_e3 = client.post(
        "/api/v1/research-agent/campaigns",
        headers=H,
        json={
            "template_id": "civ_symbols_polarization",
            "title": "文化紋章と二極化の自律検証",
            "seeds": [101, 102, 103],
            "horizon_ticks": 60,
            "include_causal_intervention": True,
        },
    )
    assert r_e3.status_code == 201, r_e3.text
    c_e3_init = data(r_e3)
    assert c_e3_init["title"] == "文化紋章と二極化の自律検証"

    r_null = client.post(
        "/api/v1/research-agent/campaigns",
        headers=H,
        json={
            "template_id": "civ_null_sanity_check",
            "seeds": [101, 102],
            "horizon_ticks": 40,
            "include_causal_intervention": False,
        },
    )
    assert r_null.status_code == 201, r_null.text
    c_null_init = data(r_null)

    c_e3 = wait_campaign(client, c_e3_init["id"])
    c_null = wait_campaign(client, c_null_init["id"])

    # List endpoint returns both campaigns
    listed = data(client.get("/api/v1/research-agent/campaigns"))
    listed_ids = {item["id"] for item in listed}
    assert c_e3["id"] in listed_ids
    assert c_null["id"] in listed_ids

    # Verify E3 causal polarization campaign + DiscoveryLedger link
    assert c_e3["status"] == "completed"
    assert c_e3["verdict"] == "validated"
    assert c_e3["evidence_level"] == "E3"
    assert len(c_e3["trials"]) == 9
    assert c_e3["report"]["stats"]["conservation_max_residual"] < 1e-8
    assert c_e3["report"]["stats"]["treatment_vs_control"]["cliffs_delta"] > 0.5
    assert c_e3["report"]["stats"]["treatment_vs_intervention"]["passed"] is True
    assert c_e3["report"]["observations"]
    assert c_e3["report"]["limitations"]
    assert c_e3["report"]["next_experiment"]
    e3_did = c_e3["discovery_id"]
    assert e3_did

    e3_disc = data(client.get(f"/api/v1/discoveries/{e3_did}"))
    assert e3_disc["status"] == "validated"
    assert e3_disc["evidence_level"] == "E3"
    e3_rec = data(client.get(f"/api/v1/discoveries/{e3_did}/record"))
    assert e3_rec["discovery"]["id"] == e3_did
    assert e3_rec["discovery"]["evidence_level"] == "E3"

    # Verify null sanity check produces honest rejected E1 + DiscoveryLedger record
    assert c_null["status"] == "completed"
    assert c_null["verdict"] == "rejected"
    assert c_null["evidence_level"] == "E1"
    assert len(c_null["trials"]) == 4
    null_did = c_null["discovery_id"]
    assert null_did

    null_disc = data(client.get(f"/api/v1/discoveries/{null_did}"))
    assert null_disc["status"] == "rejected"
    assert null_disc["evidence_level"] == "E1"


def test_research_agent_cancel_campaign(client: TestClient) -> None:
    """Cancelling an active campaign requires token and cleanly transitions to cancelled."""
    r = client.post(
        "/api/v1/research-agent/campaigns",
        headers=H,
        json={
            "template_id": "civ_norms_altruism",
            "seeds": [101, 102, 103, 104],
            "horizon_ticks": 300,
            "include_causal_intervention": True,
        },
    )
    assert r.status_code == 201, r.text
    cid = data(r)["id"]

    # Missing token must be rejected with 403
    unauth = client.post(f"/api/v1/research-agent/campaigns/{cid}/cancel")
    assert unauth.status_code == 403

    cancelled = data(client.post(f"/api/v1/research-agent/campaigns/{cid}/cancel", headers=H))
    assert cancelled["status"] == "cancelled"

    fetched = data(client.get(f"/api/v1/research-agent/campaigns/{cid}"))
    assert fetched["status"] == "cancelled"
