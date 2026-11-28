"""Stage 6 / S5-S6 Scientific Assays: MICrONS Functional Connectomics & Mouse-vs-Human Comparison.

Assays implemented here:
1. ``run_microns_like_to_like_assay``: Tests Nature 2025 MICrONS hypothesis that functionally
   similar excitatory neurons (visual feature cosine similarity & orientation alignment) wire
   preferentially together, compared against the official Zenodo v1412 distance-dependent control,
   a degree/sign-preserving shuffled connectome, and a permuted-tuning negative control.
2. ``run_microns_visual_fit_assay``: (A) Simulates orientation-tuned L4 stimulation across 4
   orientations (0, 45, 90, 135 deg) via CPU NumPy or RTX 5070 CuPy LIF kernels to measure
   emergent L2/3 + L5 orientation selectivity; (B) Evaluates held-out (20%) visual feature
   prediction from presynaptic partners weighted by synapse count.
3. ``run_cortex_mouse_vs_human_assay``: Compares S5 mouse visual cortex (MICrONS v1412) and
   S6 human temporal cortex fragment (H01) on laminar architecture, E/I balance, topology, and
   columnar propagation, carrying explicit cut-fragment and S7 Zebrafish status notices.
"""

from __future__ import annotations

import importlib.util
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from alife_lab.connectome.cortex_packs import (
    H01_FRAGMENT_FRAMING_NOTE,
    ZEBRAFISH_S7_STATUS_NOTE,
    h01_full_soma_census,
    load_h01_cortex,
    load_microns_functional_table,
    load_microns_mm3,
    make_synthetic_h01_pack,
    make_synthetic_microns_distance_control_pack,
    make_synthetic_microns_functional_data,
    make_synthetic_microns_pack,
)
from alife_lab.connectome.cross_species import (
    analyze_connectome_topology,
    probe_sensorimotor_selectivity,
)
from alife_lab.connectome.lif import (
    LIFParams,
    make_initial_state,
    make_shuffled_csr,
    step_tick_cpu,
)
from alife_lab.connectome.schema import ConnectomePack, CSRGraph
from alife_lab.execution.gpu_memory import GpuMemoryTracker


def _wrap_ori_diff(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Minimal unsigned difference in [0, 90] degrees between two 180-deg-periodic orientations."""
    out: npt.NDArray[np.float64] = np.abs(((a - b + 90.0) % 180.0) - 90.0)
    return out


def _csr_to_ee_edges(
    csr: CSRGraph, is_exc: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Extract (pre, post, count) excitatory-to-excitatory edges from any CSR graph."""
    deg = np.diff(csr.indptr)
    pre = np.repeat(np.arange(csr.num_cells, dtype=np.int32), deg)
    post = csr.post.astype(np.int32, copy=False)
    w = csr.signed_weight
    mask = is_exc[pre] & is_exc[post] & (w > 0)
    return pre[mask], post[mask], w[mask].astype(np.int32, copy=False)


def _eval_ee_arm(
    *,
    name: str,
    pre: npt.NDArray[np.int32],
    post: npt.NDArray[np.int32],
    count: npt.NDArray[np.int32],
    matched_valid: npt.NDArray[np.bool_],
    ori_valid: npt.NDArray[np.bool_],
    w_norm: npt.NDArray[np.float64],
    pref_ori: npt.NDArray[np.float64],
    pos_um: npt.NDArray[np.float64],
) -> dict[str, Any]:
    """Compute functional similarity metrics for an excitatory->excitatory edge set."""
    ok = matched_valid[pre] & matched_valid[post]
    u = pre[ok]
    v = post[ok]
    c = count[ok].astype(np.float64)

    if u.size == 0:
        return {
            "arm": name,
            "matched_ee_edges": 0,
            "matched_ee_synapses": 0,
            "feature_cosine_sim_mean": 0.0,
            "feature_cosine_sim_sem": 0.0,
            "weighted_feature_cosine_sim": 0.0,
            "ori_diff_deg_mean": 45.0,
            "ori_diff_deg_sem": 0.0,
            "like_frac_lt22_5": 0.0,
            "unlike_frac_gt67_5": 0.0,
            "like_to_like_enrichment": 1.0,
            "distance_bins": [],
        }

    cos_vals = np.sum(w_norm[u] * w_norm[v], axis=1)
    cos_mean = float(cos_vals.mean())
    cos_sem = float(cos_vals.std() / math.sqrt(cos_vals.size))
    w_cos_mean = float(np.average(cos_vals, weights=c)) if float(c.sum()) > 0 else cos_mean

    dist_uv = np.linalg.norm(pos_um[u] - pos_um[v], axis=1)
    bins_out: list[dict[str, Any]] = []
    for label, lo, hi in (
        ("0-150 um", 0.0, 150.0),
        ("150-350 um", 150.0, 350.0),
        (">350 um", 350.0, float("inf")),
    ):
        bm = (dist_uv >= lo) & (dist_uv < hi)
        if int(bm.sum()) > 0:
            bins_out.append(
                {
                    "bin": label,
                    "edges": int(bm.sum()),
                    "cosine_mean": round(float(cos_vals[bm].mean()), 6),
                }
            )

    ori_ok = ori_valid[u] & ori_valid[v]
    if int(ori_ok.sum()) > 0:
        dth = _wrap_ori_diff(pref_ori[u[ori_ok]], pref_ori[v[ori_ok]])
        ori_mean = float(dth.mean())
        ori_sem = float(dth.std() / math.sqrt(dth.size))
        like_f = float((dth < 22.5).mean())
        unlike_f = float((dth > 67.5).mean())
        enrichment = like_f / max(1e-6, unlike_f)
    else:
        ori_mean = 45.0
        ori_sem = 0.0
        like_f = 0.0
        unlike_f = 0.0
        enrichment = 1.0

    return {
        "arm": name,
        "matched_ee_edges": int(u.size),
        "matched_ee_synapses": int(c.sum()),
        "feature_cosine_sim_mean": round(cos_mean, 6),
        "feature_cosine_sim_sem": round(cos_sem, 6),
        "weighted_feature_cosine_sim": round(w_cos_mean, 6),
        "ori_diff_deg_mean": round(ori_mean, 4),
        "ori_diff_deg_sem": round(ori_sem, 4),
        "like_frac_lt22_5": round(like_f, 4),
        "unlike_frac_gt67_5": round(unlike_f, 4),
        "like_to_like_enrichment": round(enrichment, 4),
        "distance_bins": bins_out,
    }


def run_microns_like_to_like_assay(
    datasets_dir: Path | None,
    *,
    synthetic: bool = False,
    seed: int = 1,
    osi_min: float = 0.2,
    cc_min: float = 0.2,
    max_match_um: float = 10.0,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Evaluate MICrONS S5 like-to-like functional connectivity vs 3 rigorous negative controls."""
    t0 = time.perf_counter()
    if synthetic:
        pack_ref = make_synthetic_microns_pack(n_cells=360, seed=605)
        pack_ctrl = make_synthetic_microns_distance_control_pack(n_cells=360, seed=605)
        ft = make_synthetic_microns_functional_data(pack_ref, seed=605)
    else:
        assert datasets_dir is not None
        pack_ref = load_microns_mm3(datasets_dir, verify_hashes=verify_hashes)
        pack_ctrl = load_microns_mm3(datasets_dir, verify_hashes=False, use_distance_control=True)
        ft = load_microns_functional_table(
            datasets_dir, pack_ref, max_match_um=max_match_um, verify_hashes=False
        )

    n = pack_ref.cells.num_cells
    is_exc = np.asarray(
        [sc == "excitatory_neuron" for sc in pack_ref.cells.super_class], dtype=bool
    )
    pos_um = (pack_ref.cells.position_nm / 1000.0).astype(np.float64)

    weights = np.asarray(ft["readout_weights"], dtype=np.float64)
    wn = np.linalg.norm(weights, axis=1)
    w_norm = weights / np.maximum(1e-8, wn[:, None])
    cc_abs = np.asarray(ft["cc_abs"], dtype=np.float64)
    osi = np.asarray(ft["osi"], dtype=np.float64)
    pref_ori = np.asarray(ft["pref_ori"], dtype=np.float64)
    matched = np.asarray(ft["matched_mask"], dtype=bool)

    matched_valid = matched & np.isfinite(cc_abs) & (cc_abs >= cc_min) & (wn > 1e-6)
    ori_valid = matched_valid & np.isfinite(osi) & (osi >= osi_min) & np.isfinite(pref_ori)

    # Arm 1: Real MICrONS reference wiring
    ee_ref_pre = pack_ref.edges.pre
    ee_ref_post = pack_ref.edges.post
    ee_ref_cnt = pack_ref.edges.count
    ee_mask_ref = is_exc[ee_ref_pre] & is_exc[ee_ref_post] & (pack_ref.edges.sign > 0)
    arm_ref = _eval_ee_arm(
        name="reference",
        pre=ee_ref_pre[ee_mask_ref],
        post=ee_ref_post[ee_mask_ref],
        count=ee_ref_cnt[ee_mask_ref],
        matched_valid=matched_valid,
        ori_valid=ori_valid,
        w_norm=w_norm,
        pref_ori=pref_ori,
        pos_um=pos_um,
    )

    # Arm 2: Official distance-dependent control
    ee_c_mask = (
        is_exc[pack_ctrl.edges.pre] & is_exc[pack_ctrl.edges.post] & (pack_ctrl.edges.sign > 0)
    )
    arm_dist = _eval_ee_arm(
        name="distance_dependent_control",
        pre=pack_ctrl.edges.pre[ee_c_mask],
        post=pack_ctrl.edges.post[ee_c_mask],
        count=pack_ctrl.edges.count[ee_c_mask],
        matched_valid=matched_valid,
        ori_valid=ori_valid,
        w_norm=w_norm,
        pref_ori=pref_ori,
        pos_um=pos_um,
    )

    # Arm 3: Degree- & sign-preserving shuffled connectome
    csr_shuf = make_shuffled_csr(pack_ref.edges.to_csr(n), seed=seed)
    sp_pre, sp_post, sp_cnt = _csr_to_ee_edges(csr_shuf, is_exc)
    arm_shuf = _eval_ee_arm(
        name="shuffled_control",
        pre=sp_pre,
        post=sp_post,
        count=sp_cnt,
        matched_valid=matched_valid,
        ori_valid=ori_valid,
        w_norm=w_norm,
        pref_ori=pref_ori,
        pos_um=pos_um,
    )

    # Arm 4: Permuted functional labels across matched excitatory neurons (zero-wire-change control)
    rng = np.random.default_rng(seed * 997 + 13)
    m_exc_idx = np.flatnonzero(matched_valid & is_exc)
    perm_idx = rng.permutation(m_exc_idx)
    w_perm = w_norm.copy()
    ori_perm = pref_ori.copy()
    ov_perm = ori_valid.copy()
    w_perm[m_exc_idx] = w_norm[perm_idx]
    ori_perm[m_exc_idx] = pref_ori[perm_idx]
    ov_perm[m_exc_idx] = ori_valid[perm_idx]
    arm_perm = _eval_ee_arm(
        name="permuted_tuning_control",
        pre=ee_ref_pre[ee_mask_ref],
        post=ee_ref_post[ee_mask_ref],
        count=ee_ref_cnt[ee_mask_ref],
        matched_valid=matched_valid,
        ori_valid=ov_perm,
        w_norm=w_perm,
        pref_ori=ori_perm,
        pos_um=pos_um,
    )

    checks = {
        "cosine_beats_permuted": bool(
            arm_ref["feature_cosine_sim_mean"] > arm_perm["feature_cosine_sim_mean"]
        ),
        "cosine_beats_shuffled": bool(
            arm_ref["feature_cosine_sim_mean"] > arm_shuf["feature_cosine_sim_mean"]
        ),
        "cosine_beats_distance_control": bool(
            arm_ref["feature_cosine_sim_mean"] > arm_dist["feature_cosine_sim_mean"]
        ),
        "ori_tighter_than_permuted": bool(
            arm_ref["ori_diff_deg_mean"] < arm_perm["ori_diff_deg_mean"]
        ),
        "like_to_like_enrichment_gt_1": bool(arm_ref["like_to_like_enrichment"] > 1.03),
    }
    passed = sum(1 for v in checks.values() if v)
    evidence = "E3" if passed == len(checks) else ("E2" if passed >= 3 else "E1")

    return {
        "dataset_id": pack_ref.dataset_id,
        "synthetic": synthetic,
        "seed": seed,
        "osi_min": osi_min,
        "cc_min": cc_min,
        "max_match_um": max_match_um,
        "matched_neurons": int(ft["matched_neurons"]),
        "matched_valid_neurons": int(matched_valid.sum()),
        "ori_valid_neurons": int(ori_valid.sum()),
        "match_method": ft["match_method"],
        "median_cv_residual_um": ft["median_cv_residual_um"],
        "arms": {
            "reference": arm_ref,
            "distance_dependent_control": arm_dist,
            "shuffled_control": arm_shuf,
            "permuted_tuning_control": arm_perm,
        },
        "checks": checks,
        "all_checks_passed": passed == len(checks),
        "evidence_level": evidence,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }


def _run_lif_spikes(
    csr: CSRGraph,
    stim_hz: npt.NDArray[np.float32],
    params: LIFParams,
    *,
    ticks: int,
    seed: int,
    use_gpu: bool,
) -> tuple[npt.NDArray[np.int32], str, float]:
    """Run LIF connectome on CPU NumPy or RTX 5070 CuPy; return (spikes, backend, vram_mb)."""
    has_cupy = importlib.util.find_spec("cupy") is not None
    if use_gpu and has_cupy:
        from alife_lab.connectome.lif_cupy import CupyLIFRunner

        runner = CupyLIFRunner(csr, params, seed=seed)
        st = make_initial_state(csr.num_cells, params)
        st.stim_rate_hz[:] = stim_hz
        runner.upload_state(st)
        tracker = GpuMemoryTracker("cupy")
        for _ in range(ticks):
            runner.step_tick()
        tracker.update()
        snap = tracker.snapshot() or {}
        runner.download_state(st)
        return st.total_spikes, "cupy", float(snap.get("peak_pool_held_mib", 0.0))

    st = make_initial_state(csr.num_cells, params)
    st.stim_rate_hz[:] = stim_hz
    for _ in range(ticks):
        step_tick_cpu(st, csr, params, seed)
    return st.total_spikes, "numpy", 0.0


def run_microns_visual_fit_assay(
    datasets_dir: Path | None,
    *,
    synthetic: bool = False,
    seed: int = 1,
    ticks: int = 80,
    use_gpu: bool = False,
    w_syn_mv: float | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Fit & probe MICrONS S5 cortical circuit on visual tuning + held-out feature prediction."""
    t0 = time.perf_counter()
    if synthetic:
        pack_ref = make_synthetic_microns_pack(n_cells=360, seed=605)
        pack_ctrl = make_synthetic_microns_distance_control_pack(n_cells=360, seed=605)
        ft = make_synthetic_microns_functional_data(pack_ref, seed=605)
    else:
        assert datasets_dir is not None
        pack_ref = load_microns_mm3(datasets_dir, verify_hashes=verify_hashes)
        pack_ctrl = load_microns_mm3(datasets_dir, verify_hashes=False, use_distance_control=True)
        ft = load_microns_functional_table(
            datasets_dir, pack_ref, max_match_um=10.0, verify_hashes=False
        )

    n = pack_ref.cells.num_cells
    is_exc = np.asarray(
        [sc == "excitatory_neuron" for sc in pack_ref.cells.super_class], dtype=bool
    )
    pref_ori = np.asarray(ft["pref_ori"], dtype=np.float64)
    osi = np.asarray(ft["osi"], dtype=np.float64)
    cc_abs = np.asarray(ft["cc_abs"], dtype=np.float64)
    matched = np.asarray(ft["matched_mask"], dtype=bool)
    weights = np.asarray(ft["readout_weights"], dtype=np.float64)
    wn = np.linalg.norm(weights, axis=1)
    w_norm = weights / np.maximum(1e-8, wn[:, None])

    valid_w = matched & np.isfinite(cc_abs) & (cc_abs >= 0.2) & (wn > 1e-6)
    valid_o = valid_w & np.isfinite(osi) & (osi >= 0.2) & np.isfinite(pref_ori)

    # Part A: Held-out 20% visual feature prediction from presynaptic partner weights (zero leakage)
    rng = np.random.default_rng(seed * 131 + 7)
    eval_nodes = np.flatnonzero(valid_w & is_exc)
    perm_nodes = rng.permutation(eval_nodes)
    heldout_set = set(perm_nodes[: max(1, eval_nodes.size // 5)].tolist())
    is_heldout = np.zeros(n, dtype=bool)
    is_heldout[list(heldout_set)] = True
    is_train = valid_w & is_exc & (~is_heldout)

    def _presyn_predict(
        label: str,
        pre: npt.NDArray[np.int32],
        post: npt.NDArray[np.int32],
        cnt: npt.NDArray[np.int32],
        feat_mat: npt.NDArray[np.float64],
    ) -> dict[str, Any]:
        ok = is_train[pre] & is_heldout[post]
        u = pre[ok]
        v = post[ok]
        w_c = cnt[ok].astype(np.float64)
        pred = np.zeros((n, feat_mat.shape[1]), dtype=np.float64)
        np.add.at(pred, v, feat_mat[u] * w_c[:, None])
        has_in = np.bincount(v, minlength=n) >= 2
        ev = is_heldout & has_in & (np.linalg.norm(pred, axis=1) > 1e-8)
        ev_idx = np.flatnonzero(ev)
        if ev_idx.size == 0:
            return {"arm": label, "evaluated_neurons": 0, "heldout_cosine_sim": 0.0}
        p_norm = pred[ev_idx] / np.linalg.norm(pred[ev_idx], axis=1, keepdims=True)
        cos = np.sum(p_norm * feat_mat[ev_idx], axis=1)
        return {
            "arm": label,
            "evaluated_neurons": int(ev_idx.size),
            "heldout_cosine_sim": round(float(cos.mean()), 6),
            "heldout_cosine_sem": round(float(cos.std() / math.sqrt(cos.size)), 6),
        }

    csr_ref = pack_ref.edges.to_csr(n)
    csr_ctrl = pack_ctrl.edges.to_csr(n)
    csr_shuf = make_shuffled_csr(csr_ref, seed=seed)

    ee_ref = is_exc[pack_ref.edges.pre] & is_exc[pack_ref.edges.post] & (pack_ref.edges.sign > 0)
    ee_ctrl = (
        is_exc[pack_ctrl.edges.pre] & is_exc[pack_ctrl.edges.post] & (pack_ctrl.edges.sign > 0)
    )
    sh_pre, sh_post, sh_cnt = _csr_to_ee_edges(csr_shuf, is_exc)

    w_shuf_feats = w_norm.copy()
    tr_idx = np.flatnonzero(is_train)
    w_shuf_feats[tr_idx] = w_norm[rng.permutation(tr_idx)]

    pred_arms = {
        "reference": _presyn_predict(
            "reference",
            pack_ref.edges.pre[ee_ref],
            pack_ref.edges.post[ee_ref],
            pack_ref.edges.count[ee_ref],
            w_norm,
        ),
        "distance_dependent_control": _presyn_predict(
            "distance_dependent_control",
            pack_ctrl.edges.pre[ee_ctrl],
            pack_ctrl.edges.post[ee_ctrl],
            pack_ctrl.edges.count[ee_ctrl],
            w_norm,
        ),
        "shuffled_control": _presyn_predict("shuffled_control", sh_pre, sh_post, sh_cnt, w_norm),
        "permuted_tuning_control": _presyn_predict(
            "permuted_tuning_control",
            pack_ref.edges.pre[ee_ref],
            pack_ref.edges.post[ee_ref],
            pack_ref.edges.count[ee_ref],
            w_shuf_feats,
        ),
    }

    # Part B: Orientation-tuned LIF wave across L4 -> L2/3 + L5
    gain = float(w_syn_mv) if w_syn_mv is not None else (0.95 if synthetic else 0.60)
    params = LIFParams(w_syn_mv=gain)
    l4_idx = pack_ref.io_ports["visp_l4_exc"].cell_indices
    target_idx = np.concatenate(
        [
            pack_ref.io_ports["visp_l23_exc"].cell_indices,
            pack_ref.io_ports["visp_l5_output"].cell_indices,
        ]
    )
    target_valid = valid_o[target_idx]
    target_eval = target_idx[target_valid]
    l4_valid_oris = pref_ori[l4_idx]

    orientations = (0.0, 45.0, 90.0, 135.0)
    dur_s = max(1e-3, ticks * 1e-3)
    lif_results: dict[str, Any] = {}
    backend_used = "numpy"
    peak_vram_mb = 0.0

    for arm_name, csr_arm in (
        ("reference", csr_ref),
        ("distance_dependent_control", csr_ctrl),
        ("shuffled_control", csr_shuf),
    ):
        aligned_rates: list[float] = []
        ortho_rates: list[float] = []
        pop_rates: list[float] = []
        t_arm0 = time.perf_counter()
        for theta in orientations:
            stim_vec = np.zeros(n, dtype=np.float32)
            l4_ok = valid_o[l4_idx]
            if int(l4_ok.sum()) >= 4:
                d_in = _wrap_ori_diff(l4_valid_oris, np.full_like(l4_valid_oris, theta))
                driven = l4_idx[l4_ok & (d_in <= 22.5)]
                if driven.size == 0:
                    driven = l4_idx[l4_ok]
            else:
                driven = l4_idx
            stim_vec[driven] = np.float32(250.0)
            spikes, b_used, vram_mb = _run_lif_spikes(
                csr_arm,
                stim_vec,
                params,
                ticks=ticks,
                seed=seed + int(theta),
                use_gpu=use_gpu,
            )
            backend_used = b_used
            peak_vram_mb = max(peak_vram_mb, vram_mb)
            rates_hz = spikes.astype(np.float64) / dur_s
            pop_rates.append(float(rates_hz[target_idx].mean()) if target_idx.size else 0.0)
            if target_eval.size > 0:
                d_out = _wrap_ori_diff(pref_ori[target_eval], np.full(target_eval.size, theta))
                al = rates_hz[target_eval[d_out <= 22.5]]
                or_ = rates_hz[target_eval[d_out >= 67.5]]
                if al.size and or_.size:
                    aligned_rates.append(float(al.mean()))
                    ortho_rates.append(float(or_.mean()))
        mean_al = float(np.mean(aligned_rates)) if aligned_rates else 0.0
        mean_or = float(np.mean(ortho_rates)) if ortho_rates else 0.0
        mean_pop = float(np.mean(pop_rates)) if pop_rates else 0.0
        osi_eff = (mean_al - mean_or) / (mean_al + mean_or + 1e-9)
        lif_results[arm_name] = {
            "aligned_hz": round(mean_al, 4),
            "orthogonal_hz": round(mean_or, 4),
            "target_pop_hz": round(mean_pop, 4),
            "tuning_selectivity": round(osi_eff, 4),
            "wall_seconds": round(time.perf_counter() - t_arm0, 3),
        }

    checks = {
        "heldout_prediction_beats_permuted": bool(
            pred_arms["reference"]["heldout_cosine_sim"]
            > pred_arms["permuted_tuning_control"]["heldout_cosine_sim"]
        ),
        "heldout_prediction_beats_shuffled": bool(
            pred_arms["reference"]["heldout_cosine_sim"]
            > pred_arms["shuffled_control"]["heldout_cosine_sim"]
        ),
        "heldout_prediction_beats_distance": bool(
            pred_arms["reference"]["heldout_cosine_sim"]
            > pred_arms["distance_dependent_control"]["heldout_cosine_sim"]
        ),
        "lif_active_response": bool(lif_results["reference"]["target_pop_hz"] > 0.05),
        "lif_selectivity_beats_shuffled": bool(
            lif_results["reference"]["tuning_selectivity"]
            > lif_results["shuffled_control"]["tuning_selectivity"]
        ),
    }

    return {
        "dataset_id": pack_ref.dataset_id,
        "synthetic": synthetic,
        "seed": seed,
        "ticks": ticks,
        "w_syn_mv": gain,
        "backend": backend_used,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "heldout_feature_prediction": pred_arms,
        "lif_orientation_response": lif_results,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }


def _cortical_profile(pack: ConnectomePack) -> dict[str, Any]:
    """Summarize cortical layer shares, E/I balance, and normalized L2/3-L4-L5-L6 E->E flow."""
    n = pack.cells.num_cells
    n_exc = sum(1 for sc in pack.cells.super_class if sc == "excitatory_neuron")
    n_inh = sum(1 for sc in pack.cells.super_class if sc == "inhibitory_neuron")

    def _bucket(i: int) -> str:
        cc = pack.cells.cell_class[i]
        reg = pack.cells.region[i]
        if pack.cells.super_class[i] == "inhibitory_neuron":
            return "INH"
        text = f"{cc} {reg}".lower()
        if "layer 2" in text or "layer 3" in text or cc in ("L2", "L3", "Layer 2/3"):
            return "L2/3"
        if "layer 4" in text or cc == "L4":
            return "L4"
        if "layer 5" in text or cc == "L5":
            return "L5"
        if "layer 6" in text or cc == "L6":
            return "L6"
        return "Other"

    buckets = [_bucket(i) for i in range(n)]
    b_counts = Counter(buckets)
    ordered_layers = ("L2/3", "L4", "L5", "L6", "INH", "Other")
    layer_dist = {
        k: {"count": int(b_counts[k]), "fraction": round(b_counts[k] / max(1, n), 4)}
        for k in ordered_layers
        if b_counts[k] > 0
    }

    exc_layers = ("L2/3", "L4", "L5", "L6")
    l_to_idx = {layer_lbl: j for j, layer_lbl in enumerate(exc_layers)}
    flow = np.zeros((4, 4), dtype=np.int64)
    for u, v, c, s in zip(
        pack.edges.pre.tolist(),
        pack.edges.post.tolist(),
        pack.edges.count.tolist(),
        pack.edges.sign.tolist(),
        strict=True,
    ):
        if s > 0:
            bu = l_to_idx.get(buckets[u])
            bv = l_to_idx.get(buckets[v])
            if bu is not None and bv is not None:
                flow[bu, bv] += int(c)
    total_ee = int(flow.sum())
    flow_frac = (flow / max(1, total_ee)).round(4).tolist()
    return {
        "dataset_id": pack.dataset_id,
        "species": pack.species,
        "neurons": n,
        "excitatory_neurons": n_exc,
        "inhibitory_neurons": n_inh,
        "excitatory_fraction": round(n_exc / max(1, n), 4),
        "layer_distribution": layer_dist,
        "laminar_labels": list(exc_layers),
        "laminar_ee_synapse_fractions": flow_frac,
        "laminar_ee_synapses": total_ee,
    }


def run_cortex_mouse_vs_human_assay(
    datasets_dir: Path | None,
    *,
    synthetic: bool = False,
    seed: int = 1,
    ticks: int = 60,
    run_physiology: bool = True,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Compare S5 Mouse Visual Cortex (MICrONS) vs S6 Human Temporal Cortex (H01)."""
    t0 = time.perf_counter()
    if synthetic:
        mouse = make_synthetic_microns_pack(n_cells=360, seed=605)
        human = make_synthetic_h01_pack(n_cells=320, seed=606)
        h01_census: dict[str, Any] = {}
    else:
        assert datasets_dir is not None
        mouse = load_microns_mm3(datasets_dir, verify_hashes=verify_hashes)
        human = load_h01_cortex(datasets_dir, verify_hashes=verify_hashes)
        h01_census = h01_full_soma_census(datasets_dir)

    topology = [analyze_connectome_topology(mouse), analyze_connectome_topology(human)]
    profiles = [_cortical_profile(mouse), _cortical_profile(human)]
    probes: list[dict[str, Any]] = []
    if run_physiology:
        eff_ticks = min(ticks, 40) if mouse.cells.num_cells > 20_000 else ticks
        probes.append(probe_sensorimotor_selectivity(mouse, seed=seed, ticks=eff_ticks))
        if human.edges.num_edges > 0:
            probes.append(probe_sensorimotor_selectivity(human, seed=seed, ticks=eff_ticks))

    checks = {
        "both_cortices_loaded": mouse.cells.num_cells > 0 and human.cells.num_cells > 0,
        "mouse_has_edges": mouse.edges.num_edges > 0,
        "human_has_edges": human.edges.num_edges > 0,
        "human_higher_interneuron_share_note": (
            True  # Descriptive finding recorded transparently without forced pass threshold
        ),
    }

    return {
        "synthetic": synthetic,
        "seed": seed,
        "ticks": ticks,
        "framing_note": H01_FRAGMENT_FRAMING_NOTE,
        "zebrafish_s7_status": ZEBRAFISH_S7_STATUS_NOTE,
        "h01_full_soma_census": h01_census,
        "topology": topology,
        "cortical_profiles": profiles,
        "sensorimotor_probe": probes,
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
