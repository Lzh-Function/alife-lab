"""Reference, property, CLI, API, and guarded empirical tests for Stage 6 (S5 MICrONS & S6 H01)."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from alife_lab.api.app import create_app
from alife_lab.cli import main as cli_main
from alife_lab.connectome.cortex_assays import (
    run_cortex_mouse_vs_human_assay,
    run_microns_like_to_like_assay,
    run_microns_visual_fit_assay,
)
from alife_lab.connectome.cortex_packs import (
    H01_CORTEX_REFERENCE,
    H01_FRAGMENT_FRAMING_NOTE,
    MICRONS_MM3_REFERENCE,
    ZEBRAFISH_S7_STATUS_NOTE,
    h01_cortex_reference_checks,
    h01_full_soma_census,
    load_h01_cortex,
    load_microns_functional_table,
    load_microns_mm3,
    make_synthetic_h01_pack,
    make_synthetic_microns_distance_control_pack,
    make_synthetic_microns_functional_data,
    make_synthetic_microns_pack,
    microns_mm3_reference_checks,
    murmurhash3_x86_128_low64,
)
from alife_lab.connectome.flywire import load_connectome_pack, summarize_connectome_pack
from alife_lab.connectome.registry import (
    ALLOWED_SUFFIXES,
    FORBIDDEN_SUFFIXES,
    H01_CORTEX_SPEC,
    MICRONS_MM3_SPEC,
)
from alife_lab.core.spec import ConnectomeExperiment, ExperimentSpec
from alife_lab.execution.executors import FakeExecutor
from alife_lab.service.catalog import load_presets
from alife_lab.service.settings import load_settings

ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT / "configs"


def _has_local_microns() -> bool:
    ds_dir = load_settings().resolved_datasets_dir
    rdir = ds_dir / MICRONS_MM3_SPEC.dataset_id / "raw"
    return all((rdir / f.filename).is_file() for f in MICRONS_MM3_SPEC.files)


def _has_local_h01() -> bool:
    ds_dir = load_settings().resolved_datasets_dir
    base = ds_dir / H01_CORTEX_SPEC.dataset_id
    return (base / "raw" / "somas.csv").is_file() and (
        base / "derived" / "h01_neuron_edges.parquet"
    ).is_file()


def test_stage6_registry_zero_pickle_and_spec_validation() -> None:
    assert ".pkl" in FORBIDDEN_SUFFIXES
    assert ".h5" in ALLOWED_SUFFIXES
    assert ".npy" in ALLOWED_SUFFIXES
    assert len(MICRONS_MM3_SPEC.files) == 12
    for f in (*MICRONS_MM3_SPEC.files, *H01_CORTEX_SPEC.files):
        assert Path(f.filename).suffix.lower() not in FORBIDDEN_SUFFIXES
        assert len(f.sha256) == 64

    # H01 partial-volume cortical fragment must reject scientific 'reference' mode
    with pytest.raises(ValueError, match="exploratory"):
        ExperimentSpec(
            experiment=ConnectomeExperiment(
                name="invalid_h01_ref",
                mode="reference",
                substrate="connectome",
                dataset_id="h01_cortex",
                seed=1,
            )
        )
    ok_h01 = ExperimentSpec(
        experiment=ConnectomeExperiment(
            name="valid_h01_exp",
            mode="exploratory",
            substrate="connectome",
            dataset_id="synthetic_h01_cortex",
            seed=1,
        )
    )
    assert ok_h01.experiment.dataset_id == "synthetic_h01_cortex"

    # MurmurHash3 x86_128 low64 used by Neuroglancer precomputed uint64 shard index
    h0 = murmurhash3_x86_128_low64(0)
    h1 = murmurhash3_x86_128_low64(1)
    assert isinstance(h0, int) and 0 <= h0 < (1 << 64)
    assert h0 != h1
    assert h0 == murmurhash3_x86_128_low64(0)


def test_offline_synthetic_microns_s5_and_h01_s6_packs_and_assays() -> None:
    m_pack = make_synthetic_microns_pack(n_cells=360, seed=605)
    m_ctrl = make_synthetic_microns_distance_control_pack(n_cells=360, seed=605)
    assert m_pack.cells.num_cells == 360
    assert m_ctrl.cells.num_cells == 360
    m_checks = microns_mm3_reference_checks(m_pack)
    assert all(c["ok"] for c in m_checks), m_checks

    ft = make_synthetic_microns_functional_data(m_pack, seed=605)
    assert int(ft["matched_neurons"]) > 200

    l2l = run_microns_like_to_like_assay(None, synthetic=True, seed=1)
    assert l2l["all_checks_passed"] is True, l2l["checks"]
    assert l2l["evidence_level"] == "E3"
    assert (
        l2l["arms"]["reference"]["feature_cosine_sim_mean"]
        > l2l["arms"]["distance_dependent_control"]["feature_cosine_sim_mean"]
    )
    assert (
        l2l["arms"]["reference"]["feature_cosine_sim_mean"]
        > l2l["arms"]["shuffled_control"]["feature_cosine_sim_mean"]
    )
    assert (
        l2l["arms"]["reference"]["feature_cosine_sim_mean"]
        > l2l["arms"]["permuted_tuning_control"]["feature_cosine_sim_mean"]
    )

    vfit = run_microns_visual_fit_assay(None, synthetic=True, seed=1, ticks=40, use_gpu=False)
    assert vfit["all_checks_passed"] is True, vfit["checks"]
    assert (
        vfit["heldout_feature_prediction"]["reference"]["heldout_cosine_sim"]
        > vfit["heldout_feature_prediction"]["shuffled_control"]["heldout_cosine_sim"]
    )

    h_pack = make_synthetic_h01_pack(n_cells=320, seed=606)
    h_checks = h01_cortex_reference_checks(h_pack)
    assert all(c["ok"] for c in h_checks), h_checks

    cmp_rep = run_cortex_mouse_vs_human_assay(None, synthetic=True, seed=1, ticks=30)
    assert all(cmp_rep["checks"].values()), cmp_rep["checks"]
    assert H01_FRAGMENT_FRAMING_NOTE in cmp_rep["framing_note"]
    assert cmp_rep["zebrafish_s7_status"] == ZEBRAFISH_S7_STATUS_NOTE
    assert "Fish1" in cmp_rep["zebrafish_s7_status"]
    assert len(cmp_rep["cortical_profiles"]) == 2
    assert len(cmp_rep["topology"]) == 2

    # summarize_connectome_pack dispatches Stage 6 datasets cleanly
    ds_dir = Path("/nonexistent")
    s_m = load_connectome_pack("synthetic_microns_v1", ds_dir, verify_hashes=False)
    s_h = load_connectome_pack("synthetic_h01_cortex", ds_dir, verify_hashes=False)
    assert summarize_connectome_pack(s_m)["counts"]["cells"] == 360
    assert summarize_connectome_pack(s_h)["counts"]["cells"] == 320


def test_stage6_presets_cli_and_api_run_step_inspect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    presets = load_presets(CONFIGS_DIR)
    for pid in (
        "connectome_microns_mm3",
        "connectome_microns_mm3_shuffled",
        "connectome_h01_cortex",
        "connectome_h01_cortex_shuffled",
    ):
        assert pid in presets, f"missing preset {pid}"
        assert presets[pid].spec.experiment.mode == "exploratory"

    assert (
        cli_main(["connectome", "microns-like-to-like", "--synthetic", "--seed", "1", "--json"])
        == 0
    )
    out1 = json.loads(capsys.readouterr().out)
    assert out1["all_checks_passed"] is True

    assert (
        cli_main(
            [
                "connectome",
                "microns-visual-fit",
                "--synthetic",
                "--ticks",
                "30",
                "--seed",
                "1",
                "--json",
            ]
        )
        == 0
    )
    out2 = json.loads(capsys.readouterr().out)
    assert out2["all_checks_passed"] is True

    assert (
        cli_main(
            [
                "connectome",
                "cortex-compare",
                "--synthetic",
                "--ticks",
                "25",
                "--seed",
                "1",
                "--json",
            ]
        )
        == 0
    )
    out3 = json.loads(capsys.readouterr().out)
    assert all(out3["checks"].values())

    # End-to-end API launch, step, and cell inspect for synthetic S5 and S6
    settings = replace(
        load_settings(),
        runs_root=tmp_path / "runs",
        home=tmp_path / "home",
        configs_dir=CONFIGS_DIR,
        frontend_dist=tmp_path / "no_dist",
    )
    token = "stage6-csrf"
    app = create_app(settings, FakeExecutor(), token, port=8000, extra_hosts=("testserver",))
    with TestClient(app) as client:
        h = {"X-ALife-Token": token}
        for ds_id, stim_port in (
            ("synthetic_microns_v1", "visp_l4_exc"),
            ("synthetic_h01_cortex", "h01_l4_exc"),
        ):
            spec_payload = ExperimentSpec(
                experiment=ConnectomeExperiment(
                    name=f"api_{ds_id}",
                    mode="exploratory",
                    substrate="connectome",
                    dataset_id=ds_id,  # type: ignore[arg-type]
                    stimuli=[{"port": stim_port, "rate_hz": 200.0}],
                    seed=1,
                )
            ).model_dump(mode="json")
            r = client.post(
                "/api/v1/experiments",
                json={
                    "spec": spec_payload,
                    "profile_id": "cpu_dev",
                    "ticks_per_second": 0,
                    "auto_start": True,
                    "start_paused": True,
                },
                headers=h,
            )
            assert r.status_code == 201, r.text
            rid = r.json()["data"]["id"]
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if client.get(f"/api/v1/experiments/{rid}").json()["data"]["state"] == "paused":
                    break
                time.sleep(0.02)
            st = client.post(f"/api/v1/experiments/{rid}/step", json={"count": 2}, headers=h)
            assert st.status_code == 200, st.text
            insp = client.get(f"/api/v1/experiments/{rid}/inspect?cell_index=0")
            assert insp.status_code == 200, insp.text
            assert insp.json()["data"]["dataset_id"] == ds_id
            client.post(f"/api/v1/experiments/{rid}/cancel", headers=h)


@pytest.mark.skipif(
    not (_has_local_microns() and _has_local_h01()),
    reason="Empirical S5 MICrONS or S6 H01 connectome datasets not downloaded locally",
)
def test_real_empirical_s5_microns_and_s6_h01_datasets() -> None:
    ds_dir = load_settings().resolved_datasets_dir

    # S5 MICrONS v1412 + distance control + 2P-EM functional matching
    microns = load_microns_mm3(ds_dir, verify_hashes=True)
    assert microns.cells.num_cells == MICRONS_MM3_REFERENCE["neurons"]
    assert microns.edges.num_edges == MICRONS_MM3_REFERENCE["condensed_edges"]
    assert all(c["ok"] for c in microns_mm3_reference_checks(microns))

    ctrl = load_microns_mm3(ds_dir, verify_hashes=False, use_distance_control=True)
    assert ctrl.edges.num_edges > 2_000_000

    ft = load_microns_functional_table(ds_dir, microns, max_match_um=10.0, verify_hashes=False)
    assert int(ft["matched_neurons"]) > 15_000

    l2l = run_microns_like_to_like_assay(ds_dir, synthetic=False, seed=1, verify_hashes=False)
    assert l2l["all_checks_passed"] is True, l2l["checks"]

    # S6 H01 16,087 neurons + extracted neuron-to-neuron edges + 49,379 total somas census
    h01 = load_h01_cortex(ds_dir, verify_hashes=True)
    assert h01.cells.num_cells == H01_CORTEX_REFERENCE["neurons"]
    assert h01.edges.num_edges > 25_000
    assert all(c["ok"] for c in h01_cortex_reference_checks(h01))
    census = h01_full_soma_census(ds_dir)
    assert census["total_somas"] == H01_CORTEX_REFERENCE["total_somas_csv"]
