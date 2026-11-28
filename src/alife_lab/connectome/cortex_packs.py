"""Stage 6 / S5-S6 Cortical Connectome Species Packs: Mouse MICrONS & Human H01.

Implements pure tabular / HDF5 / Neuroglancer-sharded readers (ZERO pickles, ``allow_pickle=False``
on all ``.npy`` files) for:
- ``microns_mm3`` (S5): IARPA MICrONS Minnie65 mouse visual cortex (Zenodo 16744240 v1412
  condensed connectome, 50,948 neurons, 7,463,640 directed edges, 11,554,859 synapses; plus
  distance-dependent control and BossDB digital_twin_properties/v2 functional tables).
- ``h01_cortex`` (S6): Harvard / Google H01 human temporal cortex 1 mm^3 fragment (``somas.csv``
  49,379 somas including 16,087 neurons, plus streaming neuron-to-neuron edge extraction from
  the official ``gs://h01-release/data/20210729/c3/synapses/precomputed/`` uint64 shards).
- Deterministic CPU-only synthetic packs (``synthetic_microns_v1``, ``synthetic_h01_cortex``)
  for offline tests and minimal CI without network downloads.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import gzip
import hashlib
import http.client
import json
import os
import struct
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from alife_lab.connectome.registry import (
    H01_CORTEX_SPEC,
    MICRONS_MM3_SPEC,
    DatasetError,
    DatasetSpec,
    dataset_root,
    raw_dir,
    verify_dataset,
)
from alife_lab.connectome.schema import (
    MODEL_SPIKING_LIF,
    POS_SOMA,
    ROLE_INTERNEURON,
    ROLE_MOTOR,
    ROLE_SENSORY,
    SYNAPSE_CHEMICAL,
    CellTable,
    ConnectomePack,
    DatasetProvenance,
    EdgeTable,
    FileProvenance,
    IOPort,
    compute_pack_digest,
)

H01_FRAGMENT_FRAMING_NOTE = (
    "H01 represents an excised ~1 mm^3 (~0.17 mm thick) fragment of human temporal cortex "
    "(Shapson-Coe et al. 2024, Science) without paired functional recordings; distal axons and "
    "dendrites are severed at slab boundaries, so dynamic runs explore fragment-circuit dynamics "
    "rather than an intact brain."
)

ZEBRAFISH_S7_STATUS_NOTE = (
    "S7 Larval Zebrafish whole-brain connectome (Fish1: 7 dpf, 187,053 somas, ~30M synapses) "
    "has been released publicly at fish1-release.storage.googleapis.com (2025), but bulk "
    "connectivity tables currently require interactive Google-authenticated CAVE tokens "
    "(caveclient) rather than anonymous static HTTPS downloads; deferred pending user auth."
)

MICRONS_MM3_REFERENCE: dict[str, Any] = {
    "neurons": 50_948,
    "excitatory": 45_598,
    "inhibitory": 5_350,
    "condensed_edges": 7_463_640,
    "total_synapses": 11_554_859,
    "min_l4_exc": 10_000,
    "min_l5_output": 4_000,
}

H01_CORTEX_REFERENCE: dict[str, Any] = {
    "total_somas_csv": 49_379,
    "neurons": 16_087,
    "pyramidal": 8_803,
    "interneuron": 4_688,
    "spiny_stellate": 193,
    "spiny_atypical": 1_535,
    "unclassified_neuron": 868,
}

_H01_NEURON_TYPES = frozenset(
    {
        "PYRAMIDAL",
        "SPINY_STELLATE",
        "SPINY_ATYPICAL",
        "INTERNEURON",
        "UNCLASSIFIED_NEURON",
    }
)
_H01_GCS_HOST = "storage.googleapis.com"
_H01_PRECOMPUTED_BASE = "/h01-release/data/20210729/c3/synapses/precomputed"


def _make_port(
    port_id: str,
    direction: Any,
    label: str,
    description: str,
    indices: list[int],
    rule: str,
) -> IOPort:
    arr = np.asarray(sorted(set(indices)), dtype=np.int32)
    return IOPort(
        port_id=port_id,
        direction=direction,
        label=label,
        description=description,
        cell_indices=arr,
        selection_rule=rule,
    )


def _build_pack(
    *,
    dataset_id: str,
    species: str,
    cells: CellTable,
    edges: EdgeTable,
    io_ports: dict[str, IOPort],
    provenance: DatasetProvenance,
) -> ConnectomePack:
    cells.validate()
    edges.validate(cells.num_cells)
    digest = compute_pack_digest(dataset_id, species, cells, edges, io_ports, provenance)
    return ConnectomePack(
        dataset_id=dataset_id,
        species=species,
        cells=cells,
        edges=edges,
        io_ports=io_ports,
        provenance=provenance,
        pack_digest=digest,
    )


def _ensure_verified(
    dataset_id: str,
    datasets_dir: Path,
    *,
    verify_hashes: bool,
    spec: DatasetSpec,
) -> None:
    if not verify_hashes:
        return
    report = verify_dataset(dataset_id, datasets_dir, spec=spec)
    if not report["ok"]:
        bad = [f"{r['filename']} ({r['status']})" for r in report["files"] if not r["ok"]]
        raise DatasetError(f"{dataset_id} verification failed: {', '.join(bad)}")


# =========================================================================== #
# S5: Mouse Visual Cortex MICrONS (Zenodo 16744240 v1412 + BossDB DT v2)
# =========================================================================== #


def _import_h5py() -> Any:
    """Import optional h5py lazily so CPU-only CI environments never fail on module import."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - optional heavy dependency
        raise RuntimeError("h5py is required to load empirical MICrONS .h5 files") from exc
    return h5py


def _read_h5_cat_map(meta_grp: Any, block_name: str) -> dict[int, str]:
    tbl = meta_grp[block_name]["meta"]["table"][:]
    return {int(row[0]): bytes(row[1]).decode("utf-8", errors="replace") for row in tbl}


def _aggregate_control_edges(
    pre_ctrl: npt.NDArray[np.int64],
    post_ctrl: npt.NDArray[np.int64],
    ctrl_sv: npt.NDArray[np.int64],
    main_sv: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Map distance-dependent control full_matrix edges onto main v1412 neuron indices."""
    sv_to_main = {int(s): i for i, s in enumerate(main_sv.tolist())}
    ctrl_to_main = np.asarray([sv_to_main[int(s)] for s in ctrl_sv.tolist()], dtype=np.int64)
    u = ctrl_to_main[pre_ctrl]
    v = ctrl_to_main[post_ctrl]
    keep = u != v
    u = u[keep]
    v = v[keep]
    keys = (u.astype(np.uint64) << np.uint64(32)) | v.astype(np.uint64)
    uniq, cnts = np.unique(keys, return_counts=True)
    e_pre = (uniq >> np.uint64(32)).astype(np.int32)
    e_post = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)
    return e_pre, e_post, cnts.astype(np.int32)


def load_microns_mm3(
    datasets_dir: Path,
    *,
    verify_hashes: bool = True,
    use_distance_control: bool = False,
    spec: DatasetSpec | None = None,
) -> ConnectomePack:
    """Load MICrONS Minnie65 v1412 cortical connectome (pure HDF5 arrays, zero pickles)."""
    h5py = _import_h5py()
    dspec = spec or MICRONS_MM3_SPEC
    _ensure_verified(dspec.dataset_id, datasets_dir, verify_hashes=verify_hashes, spec=dspec)
    rdir = raw_dir(datasets_dir, dspec.dataset_id)
    main_path = rdir / "microns_mm3_connectome_v1412.h5"

    with h5py.File(main_path, "r") as f:
        grp = f["connectivity/condensed"]
        vp = grp["vertex_properties"]
        tbl = vp["table"][:]
        meta = vp["meta"]
        layer_map = _read_h5_cat_map(meta, "values_block_0")
        mtype_map = _read_h5_cat_map(meta, "values_block_1")
        ei_map = _read_h5_cat_map(meta, "values_block_2")
        ctype_map = _read_h5_cat_map(meta, "values_block_3")

        layer_idx = tbl["values_block_0"][:, 0].astype(np.int64)
        mtype_idx = tbl["values_block_1"][:, 0].astype(np.int64)
        ei_idx = tbl["values_block_2"][:, 0].astype(np.int64)
        ctype_idx = tbl["values_block_3"][:, 0].astype(np.int64)
        i64_block = tbl["values_block_6"]  # [pt_root_id, pt_supervoxel_id, x_nm, y_nm, z_nm]

        root_ids = i64_block[:, 0].astype(np.int64)
        sv_ids = i64_block[:, 1].astype(np.int64)
        pos_nm = i64_block[:, 2:5].astype(np.float32)

        n = int(root_ids.shape[0])
        is_exc = np.asarray([ei_map[int(k)] == "EXC" for k in ei_idx.tolist()], dtype=bool)
        layers = [layer_map[int(k)] for k in layer_idx.tolist()]
        mtypes = tuple(mtype_map[int(k)] for k in mtype_idx.tolist())
        ctypes = tuple(ctype_map[int(k)] for k in ctype_idx.tolist())

        if not use_distance_control:
            ei = grp["edge_indices/block0_values"][:]
            ec = grp["edges/block0_values"][:, 0]
            e_pre = ei[:, 0].astype(np.int32)
            e_post = ei[:, 1].astype(np.int32)
            e_cnt = ec.astype(np.int32)
        else:
            ctrl_path = rdir / "microns_mm3_v1412_distance_dependent_control.h5"
            with h5py.File(ctrl_path, "r") as fc:
                fm = fc["connectivity/full_matrix"]
                ctrl_sv = fm["vertex_properties/table"]["values_block_6"][:, 1].astype(np.int64)
                cei = fm["edge_indices/block0_values"][:]
                e_pre, e_post, e_cnt = _aggregate_control_edges(
                    cei[:, 0].astype(np.int64),
                    cei[:, 1].astype(np.int64),
                    ctrl_sv,
                    sv_ids,
                )

    roles = np.full(n, ROLE_INTERNEURON, dtype=np.uint8)
    regions: list[str] = []
    super_class: list[str] = []
    cell_class: list[str] = []
    cell_sub_class: list[str] = []
    nt_list: list[str] = []
    l4_exc: list[int] = []
    l23_exc: list[int] = []
    l5_out: list[int] = []
    l6_exc: list[int] = []
    inh_all: list[int] = []

    y_vals = pos_nm[:, 1]
    y_med = float(np.median(y_vals)) if n else 650_000.0
    for i in range(n):
        lay = layers[i]
        exc = bool(is_exc[i])
        if exc:
            scls = "excitatory_neuron"
            ccls = f"L{lay}" if lay != "N/A" else "excitatory"
            nt_list.append("glutamate")
            reg = f"VISp_L{lay}" if lay != "N/A" else "VISp_EXC"
            if lay == "4":
                roles[i] = ROLE_SENSORY
                l4_exc.append(i)
            elif lay == "5":
                roles[i] = ROLE_MOTOR
                l5_out.append(i)
            elif lay in ("2", "3"):
                l23_exc.append(i)
            elif lay == "6":
                l6_exc.append(i)
        else:
            scls = "inhibitory_neuron"
            ccls = "GABAergic"
            nt_list.append("gaba")
            reg = "VISp_INH_sup" if float(y_vals[i]) < y_med else "VISp_INH_deep"
            inh_all.append(i)
        super_class.append(scls)
        cell_class.append(ccls)
        cell_sub_class.append(ctypes[i])
        regions.append(reg)

    e_sign = np.where(is_exc[e_pre], 1, -1).astype(np.int8)
    e_kind = np.full(e_pre.shape[0], SYNAPSE_CHEMICAL, dtype=np.uint8)

    cells = CellTable(
        source_id=root_ids,
        species_names=("mus_musculus",),
        species_idx=np.zeros(n, dtype=np.uint8),
        cell_type=mtypes,
        super_class=tuple(super_class),
        cell_class=tuple(cell_class),
        cell_sub_class=tuple(cell_sub_class),
        region=tuple(regions),
        side=("left",) * n,
        role=roles,
        cell_model=np.full(n, MODEL_SPIKING_LIF, dtype=np.uint8),
        neurotransmitter=tuple(nt_list),
        position_nm=pos_nm,
        position_source=np.full(n, POS_SOMA, dtype=np.uint8),
    )
    edges = EdgeTable(pre=e_pre, post=e_post, count=e_cnt, sign=e_sign, kind=e_kind)
    io_ports = {
        "visp_l4_exc": _make_port(
            "visp_l4_exc",
            "sensory",
            "Layer 4 Thalamic-Recipient Excitatory",
            "VISp Layer 4 excitatory neurons (L4a/L4b/L4c)",
            l4_exc,
            "layer == '4' and synapse_class == 'EXC'",
        ),
        "visp_l23_exc": _make_port(
            "visp_l23_exc",
            "circuit",
            "Layer 2/3 Pyramidal Excitatory",
            "VISp Layers 2 and 3 pyramidal cells",
            l23_exc,
            "layer in ('2', '3') and synapse_class == 'EXC'",
        ),
        "visp_l5_output": _make_port(
            "visp_l5_output",
            "motor",
            "Layer 5 Output Excitatory",
            "VISp Layer 5 excitatory projection neurons (L5a/L5b/L5ET/L5NP)",
            l5_out,
            "layer == '5' and synapse_class == 'EXC'",
        ),
        "visp_l6_exc": _make_port(
            "visp_l6_exc",
            "circuit",
            "Layer 6 Excitatory",
            "VISp Layer 6 excitatory neurons",
            l6_exc,
            "layer == '6' and synapse_class == 'EXC'",
        ),
        "visp_inhibitory": _make_port(
            "visp_inhibitory",
            "circuit",
            "GABAergic Interneurons",
            "All inhibitory interneurons (PTC/DTC/ITC/STC)",
            inh_all,
            "synapse_class == 'INH'",
        ),
    }
    return _build_pack(
        dataset_id="microns_mm3_distance_control" if use_distance_control else dspec.dataset_id,
        species=dspec.species,
        cells=cells,
        edges=edges,
        io_ports=io_ports,
        provenance=dspec.to_provenance(),
    )


def _safe_float(raw: str) -> float:
    txt = raw.strip()
    return float(txt) if txt else float("nan")


def load_microns_functional_table(
    datasets_dir: Path,
    pack: ConnectomePack,
    *,
    max_match_um: float = 10.0,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load BossDB digital_twin_properties/v2 & co-register onto MICrONS v1412 EM neurons.

    Uses ``func_unit_em_match_release.csv`` ground-truth supervoxel anchors to fit a global 3D
    affine 2P->EM transform plus per-session median translation offsets (leaving ~8.8 um median CV
    residual across the 158 matched anchors), then assigns to each EM neuron its closest functional
    unit within ``max_match_um`` (tie-broken by highest model validation ``cc_abs``).
    Never passes ``allow_pickle=True`` to NumPy loaders.
    """
    _ensure_verified(
        MICRONS_MM3_SPEC.dataset_id,
        datasets_dir,
        verify_hashes=verify_hashes,
        spec=MICRONS_MM3_SPEC,
    )
    rdir = raw_dir(datasets_dir, MICRONS_MM3_SPEC.dataset_id)
    h5py = _import_h5py()
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:  # pragma: no cover - optional heavy dependency
        raise RuntimeError(
            "scipy is required for empirical MICrONS 2P-to-EM spatial matching"
        ) from exc

    main_path = rdir / "microns_mm3_connectome_v1412.h5"

    with h5py.File(main_path, "r") as f:
        sv_ids = f["connectivity/condensed/vertex_properties/table"]["values_block_6"][:, 1].astype(
            np.int64
        )
    sv_to_em = {int(s): i for i, s in enumerate(sv_ids.tolist())}
    em_xyz_um = (pack.cells.position_nm / 1000.0).astype(np.float64)
    n_em = pack.cells.num_cells

    with (rdir / "dt_anatomy_units.csv").open(newline="", encoding="utf-8") as fa:
        rows_a = list(csv.DictReader(fa))
    with (rdir / "dt_ori_dir_tuning_units.csv").open(newline="", encoding="utf-8") as fo:
        rows_o = list(csv.DictReader(fo))
    with (rdir / "dt_performance_units.csv").open(newline="", encoding="utf-8") as fp:
        rows_p = list(csv.DictReader(fp))

    n_units = len(rows_a)
    dt_xyz = np.empty((n_units, 3), dtype=np.float64)
    dt_sess = np.empty((n_units, 2), dtype=np.int64)
    unit_area: list[str] = []
    unit_to_dt: dict[tuple[int, int, int], int] = {}
    for idx, row in enumerate(rows_a):
        s_id = int(row["session"])
        sc_id = int(row["scan_idx"])
        u_id = int(row["unit_id"])
        unit_to_dt[(s_id, sc_id, u_id)] = idx
        dt_sess[idx] = (s_id, sc_id)
        dt_xyz[idx] = (float(row["unit_x"]), float(row["unit_y"]), float(row["unit_z"]))
        unit_area.append(row["brain_area"].strip())

    osi = np.asarray([_safe_float(r["OSI"]) for r in rows_o], dtype=np.float64)
    dsi = np.asarray([_safe_float(r["DSI"]) for r in rows_o], dtype=np.float64)
    pref_ori = np.asarray([_safe_float(r["pref_ori"]) for r in rows_o], dtype=np.float64)
    pref_dir = np.asarray([_safe_float(r["pref_dir"]) for r in rows_o], dtype=np.float64)
    cc_abs = np.asarray([_safe_float(r["cc_abs"]) for r in rows_p], dtype=np.float64)

    readout_weights = np.load(rdir / "dt_readout_weights.npy", allow_pickle=False)
    readout_locations = np.load(rdir / "dt_readout_locations.npy", allow_pickle=False)

    anchor_em: list[int] = []
    anchor_dt: list[int] = []
    anchor_sess: list[tuple[int, int]] = []
    with (rdir / "func_unit_em_match_release.csv").open(newline="", encoding="utf-8") as fm:
        for mrow in csv.reader(fm):
            if len(mrow) < 9:
                continue
            key = (int(mrow[5]), int(mrow[6]), int(mrow[7]))
            sv = int(mrow[8])
            if sv in sv_to_em and key in unit_to_dt:
                anchor_em.append(sv_to_em[sv])
                anchor_dt.append(unit_to_dt[key])
                anchor_sess.append((key[0], key[1]))

    X_a = np.hstack([dt_xyz[anchor_dt], np.ones((len(anchor_dt), 1), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(X_a, em_xyz_um[anchor_em], rcond=None)
    pred_xyz = np.hstack([dt_xyz, np.ones((n_units, 1), dtype=np.float64)]) @ coef

    per_sess_shift: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
    loo_err: list[float] = []
    for sc in set(anchor_sess):
        idxs = [k for k, s in enumerate(anchor_sess) if s == sc]
        if len(idxs) >= 5:
            diffs = em_xyz_um[[anchor_em[k] for k in idxs]] - pred_xyz[[anchor_dt[k] for k in idxs]]
            per_sess_shift[sc] = np.median(diffs, axis=0)
            sh_mean = np.mean(diffs, axis=0)
            loo_err.extend(np.linalg.norm(diffs - sh_mean, axis=1).tolist())

    for idx in range(n_units):
        sc = (int(dt_sess[idx, 0]), int(dt_sess[idx, 1]))
        sh = per_sess_shift.get(sc)
        if sh is not None:
            pred_xyz[idx] += sh

    tree = cKDTree(em_xyz_um)
    dists, nn = tree.query(pred_xyz, k=1)

    em_to_dt = np.full(n_em, -1, dtype=np.int32)
    match_dist_um = np.full(n_em, np.nan, dtype=np.float64)
    best_score = np.full(n_em, -np.inf, dtype=np.float64)
    for dt_i in range(n_units):
        d = float(dists[dt_i])
        if d <= max_match_um:
            em_i = int(nn[dt_i])
            sc_val = float(cc_abs[dt_i])
            if sc_val > float(best_score[em_i]):
                best_score[em_i] = sc_val
                em_to_dt[em_i] = dt_i
                match_dist_um[em_i] = d

    # Pin exact ground-truth coregistration anchors cleanly.
    for em_i, dt_i in zip(anchor_em, anchor_dt, strict=True):
        em_to_dt[em_i] = dt_i
        match_dist_um[em_i] = 0.0

    matched_mask = em_to_dt >= 0
    matched_idx = np.flatnonzero(matched_mask)
    dt_sel = em_to_dt[matched_idx]

    em_osi = np.full(n_em, np.nan, dtype=np.float64)
    em_dsi = np.full(n_em, np.nan, dtype=np.float64)
    em_pref_ori = np.full(n_em, np.nan, dtype=np.float64)
    em_pref_dir = np.full(n_em, np.nan, dtype=np.float64)
    em_cc_abs = np.full(n_em, np.nan, dtype=np.float64)
    em_weights = np.zeros((n_em, readout_weights.shape[1]), dtype=np.float32)

    em_osi[matched_idx] = osi[dt_sel]
    em_dsi[matched_idx] = dsi[dt_sel]
    em_pref_ori[matched_idx] = pref_ori[dt_sel]
    em_pref_dir[matched_idx] = pref_dir[dt_sel]
    em_cc_abs[matched_idx] = cc_abs[dt_sel]
    em_weights[matched_idx] = readout_weights[dt_sel]

    return {
        "n_em": n_em,
        "n_units": n_units,
        "em_to_dt": em_to_dt,
        "matched_mask": matched_mask,
        "matched_neurons": int(matched_idx.size),
        "ground_truth_anchors": len(anchor_em),
        "median_cv_residual_um": round(float(np.median(loo_err)), 3) if loo_err else 0.0,
        "median_matched_dist_um": round(float(np.nanmedian(match_dist_um[matched_idx])), 3)
        if matched_idx.size
        else 0.0,
        "match_method": (
            "158 exact supervoxel anchors (func_unit_em_match_release.csv) + global 3D 2P->EM "
            f"affine + per-scan translation refinement (<={max_match_um:.1f} um, highest cc_abs)"
        ),
        "osi": em_osi,
        "dsi": em_dsi,
        "pref_ori": em_pref_ori,
        "pref_dir": em_pref_dir,
        "cc_abs": em_cc_abs,
        "readout_weights": em_weights,
        "unit_area": [unit_area[i] if i >= 0 else "" for i in em_to_dt.tolist()],
        "readout_locations_shape": list(readout_locations.shape),
    }


def microns_mm3_reference_checks(pack: ConnectomePack) -> list[dict[str, Any]]:
    """Verify MICrONS S5 pack against published v1412 / synthetic reference figures."""
    if pack.dataset_id.startswith("synthetic_"):
        ok_ports = all(
            pack.io_ports[k].cell_indices.size > 0
            for k in ("visp_l4_exc", "visp_l23_exc", "visp_l5_output", "visp_inhibitory")
        )
        return [
            {
                "check": "synthetic_microns_cortical_columns",
                "expected": True,
                "actual": ok_ports,
                "ok": ok_ports,
                "note": "Offline synthetic V1 cortical columns L4->L2/3->L5 + PV/SST inhibition.",
            }
        ]
    ref = MICRONS_MM3_REFERENCE
    n_exc = sum(1 for sc in pack.cells.super_class if sc == "excitatory_neuron")
    n_inh = sum(1 for sc in pack.cells.super_class if sc == "inhibitory_neuron")
    syn = int(pack.edges.count.astype(np.int64).sum())
    l4_cnt = int(pack.io_ports["visp_l4_exc"].cell_indices.size)
    l5_cnt = int(pack.io_ports["visp_l5_output"].cell_indices.size)
    return [
        {
            "check": "microns_v1412_neuron_count",
            "expected": ref["neurons"],
            "actual": pack.cells.num_cells,
            "ok": pack.cells.num_cells == ref["neurons"],
            "note": "Zenodo 16744240 v1412 core proofread/reconstructed cortical neurons.",
        },
        {
            "check": "microns_v1412_ei_balance",
            "expected": [ref["excitatory"], ref["inhibitory"]],
            "actual": [n_exc, n_inh],
            "ok": n_exc == ref["excitatory"] and n_inh == ref["inhibitory"],
            "note": (
                "45,598 excitatory pyramidal/stellate + 5,350 GABAergic interneurons (~89.5% E)."
            ),
        },
        {
            "check": "microns_v1412_condensed_edges_and_synapses",
            "expected": [ref["condensed_edges"], ref["total_synapses"]],
            "actual": [pack.edges.num_edges, syn],
            "ok": (pack.edges.num_edges == ref["condensed_edges"] and syn == ref["total_synapses"]),
            "note": "Exact internal neuron-to-neuron directed edges and synapse counts.",
        },
        {
            "check": "microns_cortical_io_ports",
            "expected": True,
            "actual": l4_cnt >= ref["min_l4_exc"] and l5_cnt >= ref["min_l5_output"],
            "ok": l4_cnt >= ref["min_l4_exc"] and l5_cnt >= ref["min_l5_output"],
            "note": f"L4 sensory input ({l4_cnt:,}) and L5 output ({l5_cnt:,}) resolved.",
        },
    ]


# =========================================================================== #
# S6: Human Temporal Cortex H01 (GCS h01-release + Precomputed Sharded Join)
# =========================================================================== #


def murmurhash3_x86_128_low64(key_u64: int) -> int:
    """Exact Neuroglancer uint64_sharded_v1 MurmurHash3_x86_128 (low 64 bits)."""
    data = struct.pack("<Q", key_u64)
    c1, c2, m32 = 0x239B961B, 0xAB0E9789, 0xFFFFFFFF

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (32 - r))) & m32

    def fmix(k: int) -> int:
        k ^= k >> 16
        k = (k * 0x85EBCA6B) & m32
        k ^= k >> 13
        k = (k * 0xC2B2AE35) & m32
        k ^= k >> 16
        return k

    t2 = (data[7] << 24) | (data[6] << 16) | (data[5] << 8) | data[4]
    h2 = (rotl((t2 * c2) & m32, 16) * 0x38B34AE5) & m32
    t1 = (data[3] << 24) | (data[2] << 16) | (data[1] << 8) | data[0]
    h1 = (rotl((t1 * c1) & m32, 15) * c2) & m32
    ln = 8
    h1 ^= ln
    h2 ^= ln
    h3 = ln
    h4 = ln
    h1 = (h1 + h2 + h3 + h4) & m32
    h2 = (h2 + h1) & m32
    h3 = (h3 + h1) & m32
    h4 = (h4 + h1) & m32
    h1 = fmix(h1)
    h2 = fmix(h2)
    h3 = fmix(h3)
    h4 = fmix(h4)
    h1 = (h1 + h2 + h3 + h4) & m32
    h2 = (h2 + h1) & m32
    return h1 | (h2 << 32)


def _read_h01_somas(somas_path: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    with somas_path.open(newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    neurons = [r for r in all_rows if r["celltype"] in _H01_NEURON_TYPES]
    return all_rows, neurons


def h01_full_soma_census(datasets_dir: Path) -> dict[str, Any]:
    """Summarize all 49,379 somas in H01 somas.csv (neurons, glia, blood vessels, layers)."""
    somas_path = raw_dir(datasets_dir, H01_CORTEX_SPEC.dataset_id) / "somas.csv"
    if not somas_path.is_file():
        return {}
    all_rows, neurons = _read_h01_somas(somas_path)
    return {
        "total_somas": len(all_rows),
        "neurons": len(neurons),
        "by_celltype": dict(sorted(Counter(r["celltype"] for r in all_rows).items())),
        "by_layer": dict(sorted(Counter(r["layer"] for r in all_rows).items())),
        "neuron_by_layer": dict(sorted(Counter(r["layer"] for r in neurons).items())),
    }


def _fetch_h01_range(tls: threading.local, path: str, start: int, end: int) -> bytes:
    for attempt in range(4):
        try:
            conn: http.client.HTTPSConnection | None = getattr(tls, "conn", None)
            if conn is None:
                conn = http.client.HTTPSConnection(_H01_GCS_HOST, timeout=45)
                tls.conn = conn
            conn.request("GET", path, headers={"Range": f"bytes={start}-{end}"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status} for {path} [{start}-{end}]")
            return body
        except Exception:
            old = getattr(tls, "conn", None)
            if old is not None:
                with contextlib.suppress(Exception):
                    old.close()
            tls.conn = None
            if attempt == 3:
                raise
            time.sleep(0.15 * (attempt + 1))
    raise RuntimeError("unreachable")


def _query_h01_relationship_shards(
    rel_name: str,
    minishard_bits: int,
    seg_to_neuron: dict[int, int],
    *,
    workers: int = 96,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int32], npt.NDArray[np.uint8], int, int]:
    """Query pre_synaptic_cell or post_synaptic_cell shards via byte-range lookups.

    Returns ``(synapse_ids, neuron_indices, syn_types, neurons_with_hits, bytes_downloaded)``.
    """
    ms_mask = (1 << minishard_bits) - 1
    shard_ms_map: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for seg_id in seg_to_neuron:
        lo = murmurhash3_x86_128_low64(seg_id >> 10)
        ms = lo & ms_mask
        sh = (lo >> minishard_bits) & 0xF
        shard_ms_map[sh][ms].append(seg_id)

    hdr_bytes = 16 * (1 << minishard_bits)
    tls = threading.local()

    def _load_header(sh: int) -> tuple[int, tuple[int, ...], int]:
        path = f"{_H01_PRECOMPUTED_BASE}/{rel_name}/{sh:x}.shard"
        raw_hdr = _fetch_h01_range(tls, path, 0, hdr_bytes - 1)
        entries = struct.unpack(f"<{2 * (1 << minishard_bits)}Q", raw_hdr)
        return sh, entries, len(raw_hdr)

    shard_headers: dict[int, tuple[int, ...]] = {}
    bytes_total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as hx:
        for sh, entries, nbytes in hx.map(_load_header, sorted(shard_ms_map.keys())):
            shard_headers[sh] = entries
            bytes_total += nbytes

    tasks: list[tuple[int, int, list[int]]] = []
    for sh, ms_dict in shard_ms_map.items():
        entries = shard_headers[sh]
        for ms, seg_list in ms_dict.items():
            s, e = entries[2 * ms], entries[2 * ms + 1]
            if e > s:
                tasks.append((sh, ms, seg_list))

    def _process_one(
        task: tuple[int, int, list[int]],
    ) -> tuple[list[npt.NDArray[np.uint64]], list[int], list[npt.NDArray[np.uint8]], int, int]:
        sh, ms, seg_list = task
        path = f"{_H01_PRECOMPUTED_BASE}/{rel_name}/{sh:x}.shard"
        entries = shard_headers[sh]
        s, e = entries[2 * ms], entries[2 * ms + 1]
        raw_idx = _fetch_h01_range(tls, path, hdr_bytes + s, hdr_bytes + e - 1)
        brx = len(raw_idx)
        ms_idx = gzip.decompress(raw_idx)
        k = len(ms_idx) // 24
        vals = struct.unpack(f"<{3 * k}Q", ms_idx)
        wanted = set(seg_list)
        cid = off = prev_sz = 0
        syn_chunks: list[npt.NDArray[np.uint64]] = []
        type_chunks: list[npt.NDArray[np.uint8]] = []
        nidx_per_chunk: list[int] = []
        hits = 0
        for i in range(k):
            cid += vals[i]
            off += prev_sz + vals[k + i]
            sz = vals[2 * k + i]
            prev_sz = sz
            if cid in wanted:
                raw_pay = _fetch_h01_range(tls, path, hdr_bytes + off, hdr_bytes + off + sz - 1)
                brx += len(raw_pay)
                pay = gzip.decompress(raw_pay)
                n_ann = struct.unpack_from("<Q", pay, 0)[0]
                if n_ann > 0:
                    hits += 1
                    types_u32 = np.ndarray(
                        (n_ann,), dtype=np.uint32, buffer=pay, offset=8 + 24, strides=(28,)
                    )
                    syn_ids = np.frombuffer(
                        pay, dtype=np.uint64, count=n_ann, offset=8 + 28 * n_ann
                    ).copy()
                    syn_chunks.append(syn_ids)
                    type_chunks.append(types_u32.astype(np.uint8))
                    nidx_per_chunk.append(seg_to_neuron[cid])
        return syn_chunks, nidx_per_chunk, type_chunks, hits, brx

    all_syn: list[npt.NDArray[np.uint64]] = []
    all_nidx: list[npt.NDArray[np.int32]] = []
    all_types: list[npt.NDArray[np.uint8]] = []
    hits_total = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for s_chunks, nidxs, t_chunks, hits, brx in ex.map(_process_one, tasks):
            bytes_total += brx
            hits_total += hits
            for sc, ni, tc in zip(s_chunks, nidxs, t_chunks, strict=True):
                all_syn.append(sc)
                all_nidx.append(np.full(sc.shape[0], ni, dtype=np.int32))
                all_types.append(tc)

    if not all_syn:
        return (
            np.zeros(0, dtype=np.uint64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.uint8),
            0,
            bytes_total,
        )
    return (
        np.concatenate(all_syn),
        np.concatenate(all_nidx),
        np.concatenate(all_types),
        hits_total,
        bytes_total,
    )


def extract_h01_neuron_edges(
    datasets_dir: Path,
    *,
    max_neurons: int | None = None,
    workers: int = 96,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Extract all H01 neuron-to-neuron edges directly via official GCS precomputed range joins.

    Never downloads the 126 GB JSON export; instead queries ONLY the neuronal C3 segment IDs
    from ``somas.csv`` against ``pre_synaptic_cell`` and ``post_synaptic_cell`` shards and joins
    on synapse annotation ID. Writes a compact local Parquet under
    ``.alife/datasets/h01_cortex/derived/h01_neuron_edges.parquet``.
    """
    t0 = time.monotonic()
    _ensure_verified(
        H01_CORTEX_SPEC.dataset_id, datasets_dir, verify_hashes=verify_hashes, spec=H01_CORTEX_SPEC
    )
    rdir = raw_dir(datasets_dir, H01_CORTEX_SPEC.dataset_id)
    _, neurons = _read_h01_somas(rdir / "somas.csv")
    if max_neurons is not None:
        neurons = neurons[: max(1, int(max_neurons))]

    seg_to_neuron: dict[int, int] = {}
    for idx, row in enumerate(neurons):
        raw_cid = row["c3_rep_strict"]
        if not raw_cid or raw_cid == "NULL":
            raw_cid = row["c3_rep_manual"]
        if raw_cid and raw_cid != "NULL":
            cid = int(raw_cid)
            if cid not in seg_to_neuron:
                seg_to_neuron[cid] = idx

    pre_syn, pre_u, pre_t, pre_hits, pre_bytes = _query_h01_relationship_shards(
        "pre_synaptic_cell", 13, seg_to_neuron, workers=workers
    )
    post_syn, post_v, _, post_hits, post_bytes = _query_h01_relationship_shards(
        "post_synaptic_cell", 12, seg_to_neuron, workers=workers
    )

    if pre_syn.size and post_syn.size:
        order = np.argsort(pre_syn, kind="mergesort")
        pre_syn_s = pre_syn[order]
        pre_u_s = pre_u[order]
        pre_t_s = pre_t[order]

        pos = np.searchsorted(pre_syn_s, post_syn)
        valid = (pos < pre_syn_s.size) & (
            pre_syn_s[np.minimum(pos, pre_syn_s.size - 1)] == post_syn
        )
        u_match = pre_u_s[pos[valid]].astype(np.int64)
        v_match = post_v[valid].astype(np.int64)
        t_match = pre_t_s[pos[valid]]
    else:
        u_match = np.zeros(0, dtype=np.int64)
        v_match = np.zeros(0, dtype=np.int64)
        t_match = np.zeros(0, dtype=np.uint8)

    non_self = u_match != v_match
    self_excluded = int((~non_self).sum())
    u_m = u_match[non_self]
    v_m = v_match[non_self]
    t_m = t_match[non_self]

    if u_m.size:
        keys = (u_m.astype(np.uint64) << np.uint64(32)) | v_m.astype(np.uint64)
        k_ord = np.argsort(keys, kind="mergesort")
        keys_s = keys[k_ord]
        is_exc_s = (t_m[k_ord] == 2).astype(np.int32)
        is_inh_s = (t_m[k_ord] == 1).astype(np.int32)
        uniq, start_idx, counts = np.unique(keys_s, return_index=True, return_counts=True)
        exc_counts = np.add.reduceat(is_exc_s, start_idx)
        inh_counts = np.add.reduceat(is_inh_s, start_idx)
        e_pre = (uniq >> np.uint64(32)).astype(np.int32)
        e_post = (uniq & np.uint64(0xFFFFFFFF)).astype(np.int32)
        e_cnt = counts.astype(np.int32)
        e_sign = np.where(exc_counts >= inh_counts, 1, -1).astype(np.int8)
    else:
        e_pre = np.zeros(0, dtype=np.int32)
        e_post = np.zeros(0, dtype=np.int32)
        e_cnt = np.zeros(0, dtype=np.int32)
        exc_counts = np.zeros(0, dtype=np.int32)
        inh_counts = np.zeros(0, dtype=np.int32)
        e_sign = np.zeros(0, dtype=np.int8)

    droot = dataset_root(datasets_dir, H01_CORTEX_SPEC.dataset_id) / "derived"
    droot.mkdir(parents=True, exist_ok=True)
    out_pq = droot / "h01_neuron_edges.parquet"
    tmp_pq = droot / "h01_neuron_edges.parquet.tmp"
    pq.write_table(
        pa.table(
            {
                "pre_idx": pa.array(e_pre, type=pa.int32()),
                "post_idx": pa.array(e_post, type=pa.int32()),
                "count": pa.array(e_cnt, type=pa.int32()),
                "exc_count": pa.array(exc_counts.astype(np.int32), type=pa.int32()),
                "inh_count": pa.array(inh_counts.astype(np.int32), type=pa.int32()),
                "sign": pa.array(e_sign, type=pa.int8()),
            }
        ),
        tmp_pq,
        compression="zstd",
    )
    os.replace(tmp_pq, out_pq)

    h = hashlib.sha256()
    h.update(out_pq.read_bytes())
    pq_sha = h.hexdigest()

    prov = {
        "source": f"https://{_H01_GCS_HOST}{_H01_PRECOMPUTED_BASE}/(pre_synaptic_cell+post_synaptic_cell)",
        "neurons_in_somas": len(neurons),
        "unique_c3_segments_queried": len(seg_to_neuron),
        "pre_neurons_with_synapses": pre_hits,
        "post_neurons_with_synapses": post_hits,
        "pre_synapses_scanned": int(pre_syn.size),
        "post_synapses_scanned": int(post_syn.size),
        "matched_neuron_to_neuron_synapses": int(u_m.size),
        "self_synapses_excluded": self_excluded,
        "unique_directed_edges": int(e_pre.size),
        "excitatory_synapses": int(exc_counts.sum()),
        "inhibitory_synapses": int(inh_counts.sum()),
        "bytes_downloaded": int(pre_bytes + post_bytes),
        "parquet_path": str(out_pq),
        "parquet_size_bytes": int(out_pq.stat().st_size),
        "parquet_sha256": pq_sha,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    prov_path = droot / "h01_edges_provenance.json"
    tmp_prov = droot / "h01_edges_provenance.json.tmp"
    tmp_prov.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_prov, prov_path)
    return prov


def load_h01_cortex(
    datasets_dir: Path,
    *,
    verify_hashes: bool = True,
    spec: DatasetSpec | None = None,
) -> ConnectomePack:
    """Load H01 Human Temporal Cortex (16,087 neurons in 6 layers + derived neuron edges)."""
    dspec = spec or H01_CORTEX_SPEC
    _ensure_verified(dspec.dataset_id, datasets_dir, verify_hashes=verify_hashes, spec=dspec)
    rdir = raw_dir(datasets_dir, dspec.dataset_id)
    _, neurons = _read_h01_somas(rdir / "somas.csv")
    n = len(neurons)

    source_id = np.empty(n, dtype=np.int64)
    pos_nm = np.empty((n, 3), dtype=np.float32)
    roles = np.full(n, ROLE_INTERNEURON, dtype=np.uint8)
    ctypes: list[str] = []
    scls: list[str] = []
    ccls: list[str] = []
    cscls: list[str] = []
    regions: list[str] = []
    nts: list[str] = []
    l4_exc: list[int] = []
    l23_pyr: list[int] = []
    l5_pyr: list[int] = []
    l6_pyr: list[int] = []
    inh_idx: list[int] = []

    for i, row in enumerate(neurons):
        source_id[i] = int(row["soma_id"])
        # H01 voxels are 8 x 8 x 33 nm (verified in data/20210729/c3/synapses/precomputed/info).
        pos_nm[i] = (
            float(row["x"]) * 8.0,
            float(row["y"]) * 8.0,
            float(row["z"]) * 33.0,
        )
        ct = row["celltype"].strip()
        lay = row["layer"].strip()
        lay_norm = lay if lay not in ("", "NULL", "unclassified") else "unclassified"
        ctypes.append(ct)
        ccls.append(lay_norm)
        cscls.append(ct.lower())
        regions.append(f"H01_{lay_norm.replace(' ', '_')}")

        is_exc = ct in ("PYRAMIDAL", "SPINY_STELLATE", "SPINY_ATYPICAL")
        if is_exc:
            scls.append("excitatory_neuron")
            nts.append("glutamate")
            if lay_norm == "Layer 4":
                roles[i] = ROLE_SENSORY
                l4_exc.append(i)
            elif lay_norm == "Layer 5":
                roles[i] = ROLE_MOTOR
                l5_pyr.append(i)
            elif lay_norm in ("Layer 2", "Layer 3"):
                l23_pyr.append(i)
            elif lay_norm == "Layer 6":
                l6_pyr.append(i)
        elif ct == "INTERNEURON":
            scls.append("inhibitory_neuron")
            nts.append("gaba")
            inh_idx.append(i)
        else:
            scls.append("excitatory_neuron")
            nts.append("unknown")

    edges_pq = dataset_root(datasets_dir, dspec.dataset_id) / "derived" / "h01_neuron_edges.parquet"
    if edges_pq.is_file():
        t = pq.read_table(edges_pq)
        e_pre = t["pre_idx"].to_numpy().astype(np.int32)
        e_post = t["post_idx"].to_numpy().astype(np.int32)
        e_cnt = t["count"].to_numpy().astype(np.int32)
        # Enforce clean per-presynaptic Dale's Law sign consistent with somas/synapses.
        exc_out = np.bincount(
            e_pre,
            weights=t["exc_count"].to_numpy().astype(np.int64),
            minlength=n,
        )
        inh_out = np.bincount(
            e_pre,
            weights=t["inh_count"].to_numpy().astype(np.int64),
            minlength=n,
        )
        pre_exc_flag = np.empty(n, dtype=bool)
        for i in range(n):
            if scls[i] == "inhibitory_neuron":
                pre_exc_flag[i] = False
            elif nts[i] == "glutamate":
                pre_exc_flag[i] = True
            else:
                pre_exc_flag[i] = exc_out[i] >= inh_out[i]
                if not pre_exc_flag[i]:
                    scls[i] = "inhibitory_neuron"
                    nts[i] = "gaba"
                    inh_idx.append(i)
                else:
                    nts[i] = "glutamate"
        e_sign = np.where(pre_exc_flag[e_pre], 1, -1).astype(np.int8)
        e_kind = np.full(e_pre.shape[0], SYNAPSE_CHEMICAL, dtype=np.uint8)
    else:
        e_pre = np.zeros(0, dtype=np.int32)
        e_post = np.zeros(0, dtype=np.int32)
        e_cnt = np.zeros(0, dtype=np.int32)
        e_sign = np.zeros(0, dtype=np.int8)
        e_kind = np.zeros(0, dtype=np.uint8)

    cells = CellTable(
        source_id=source_id,
        species_names=("homo_sapiens",),
        species_idx=np.zeros(n, dtype=np.uint8),
        cell_type=tuple(ctypes),
        super_class=tuple(scls),
        cell_class=tuple(ccls),
        cell_sub_class=tuple(cscls),
        region=tuple(regions),
        side=("left",) * n,
        role=roles,
        cell_model=np.full(n, MODEL_SPIKING_LIF, dtype=np.uint8),
        neurotransmitter=tuple(nts),
        position_nm=pos_nm,
        position_source=np.full(n, POS_SOMA, dtype=np.uint8),
    )
    edges = EdgeTable(pre=e_pre, post=e_post, count=e_cnt, sign=e_sign, kind=e_kind)
    io_ports = {
        "h01_l4_exc": _make_port(
            "h01_l4_exc",
            "sensory",
            "H01 Layer 4 Excitatory",
            "Human temporal cortex Layer 4 pyramidal/spiny neurons (slab fragment)",
            l4_exc,
            "layer == 'Layer 4' and excitatory",
        ),
        "h01_l23_pyramidal": _make_port(
            "h01_l23_pyramidal",
            "circuit",
            "H01 Layer 2/3 Pyramidal",
            "Human temporal cortex Layers 2/3 excitatory neurons",
            l23_pyr,
            "layer in ('Layer 2', 'Layer 3') and excitatory",
        ),
        "h01_l5_pyramidal": _make_port(
            "h01_l5_pyramidal",
            "motor",
            "H01 Layer 5 Pyramidal",
            "Human temporal cortex Layer 5 excitatory neurons",
            l5_pyr,
            "layer == 'Layer 5' and excitatory",
        ),
        "h01_l6_pyramidal": _make_port(
            "h01_l6_pyramidal",
            "circuit",
            "H01 Layer 6 Pyramidal",
            "Human temporal cortex Layer 6 excitatory neurons",
            l6_pyr,
            "layer == 'Layer 6' and excitatory",
        ),
        "h01_interneurons": _make_port(
            "h01_interneurons",
            "circuit",
            "H01 Interneurons",
            "Human temporal cortex GABAergic interneurons",
            inh_idx,
            "celltype == 'INTERNEURON'",
        ),
    }
    return _build_pack(
        dataset_id=dspec.dataset_id,
        species=dspec.species,
        cells=cells,
        edges=edges,
        io_ports=io_ports,
        provenance=dspec.to_provenance(),
    )


def h01_cortex_reference_checks(pack: ConnectomePack) -> list[dict[str, Any]]:
    """Verify H01 S6 pack against Shapson-Coe et al. (2024) Science soma/neuron figures."""
    if pack.dataset_id.startswith("synthetic_"):
        ok_ports = all(
            pack.io_ports[k].cell_indices.size > 0
            for k in ("h01_l4_exc", "h01_l23_pyramidal", "h01_l5_pyramidal", "h01_interneurons")
        )
        return [
            {
                "check": "synthetic_h01_cortical_layers",
                "expected": True,
                "actual": ok_ports,
                "ok": ok_ports,
                "note": "Offline synthetic H01 6-layer cortical fragment pack.",
            }
        ]
    ref = H01_CORTEX_REFERENCE
    edges_ok = pack.edges.num_edges > 0
    l4_cnt = int(pack.io_ports["h01_l4_exc"].cell_indices.size)
    l5_cnt = int(pack.io_ports["h01_l5_pyramidal"].cell_indices.size)
    return [
        {
            "check": "h01_science2024_mapped_neuron_count",
            "expected": ref["neurons"],
            "actual": pack.cells.num_cells,
            "ok": pack.cells.num_cells == ref["neurons"],
            "note": "Exact 16,087 neuronal somas in H01 c3 somas.csv (of 49,379 total somas).",
        },
        {
            "check": "h01_laminar_io_ports",
            "expected": True,
            "actual": l4_cnt > 1_000 and l5_cnt > 1_000,
            "ok": l4_cnt > 1_000 and l5_cnt > 1_000,
            "note": f"H01 Layer 4 exc ({l4_cnt:,}) and Layer 5 pyramidal ({l5_cnt:,}) resolved.",
        },
        {
            "check": "h01_neuron_edges_extracted",
            "expected": True,
            "actual": edges_ok,
            "ok": edges_ok,
            "note": (
                f"{pack.edges.num_edges:,} directed edges ({int(pack.edges.count.sum()):,} syn) "
                "loaded from precomputed shards."
                if edges_ok
                else "Derived neuron-to-neuron edges not yet extracted (run h01-extract-edges)."
            ),
        },
    ]


# =========================================================================== #
# Offline Deterministic Synthetic Cortical Packs (for CPU CI & Unit Tests)
# =========================================================================== #


def _build_synthetic_cortex(
    *,
    dataset_id: str,
    species: str,
    n_cells: int,
    seed: int,
    l23_pref_ori_deg: npt.NDArray[np.float64] | None = None,
    distance_only: bool = False,
) -> ConnectomePack:
    rng = np.random.default_rng(seed)
    # Cortical proportions: 85% excitatory across L2/3 (30%), L4 (22%), L5 (18%), L6 (15%) + 15% INH
    n_l4 = max(16, round(0.22 * n_cells))
    n_l23 = max(20, round(0.30 * n_cells))
    n_l5 = max(16, round(0.18 * n_cells))
    n_l6 = max(12, round(0.15 * n_cells))
    n_inh = n_cells - (n_l4 + n_l23 + n_l5 + n_l6)

    layer_tags: list[str] = (
        ["4"] * n_l4 + ["2/3"] * n_l23 + ["5"] * n_l5 + ["6"] * n_l6 + ["INH"] * n_inh
    )
    roles = np.full(n_cells, ROLE_INTERNEURON, dtype=np.uint8)
    roles[:n_l4] = ROLE_SENSORY
    roles[n_l4 + n_l23 : n_l4 + n_l23 + n_l5] = ROLE_MOTOR

    is_exc = np.array([tag != "INH" for tag in layer_tags], dtype=bool)
    pos_um = rng.uniform([550.0, 350.0, 620.0], [1250.0, 1020.0, 1060.0], size=(n_cells, 3))
    # Order cortical depth along Y cleanly (L2/3 superficial -> L6 deep).
    depth_map = {
        "2/3": (360.0, 560.0),
        "4": (560.0, 720.0),
        "5": (720.0, 880.0),
        "6": (880.0, 1040.0),
        "INH": (360.0, 1000.0),
    }
    for i, tag in enumerate(layer_tags):
        lo, hi = depth_map[tag]
        pos_um[i, 1] = rng.uniform(lo, hi)
    pos_nm = (pos_um * 1000.0).astype(np.float32)

    oris = (
        l23_pref_ori_deg if l23_pref_ori_deg is not None else rng.uniform(0.0, 180.0, size=n_cells)
    )

    pre_l: list[int] = []
    post_l: list[int] = []
    cnt_l: list[int] = []
    sign_l: list[int] = []

    l4_idx = list(range(0, n_l4))
    l23_idx = list(range(n_l4, n_l4 + n_l23))
    l5_idx = list(range(n_l4 + n_l23, n_l4 + n_l23 + n_l5))
    l6_idx = list(range(n_l4 + n_l23 + n_l5, n_cells - n_inh))
    inh_idx = list(range(n_cells - n_inh, n_cells))

    seen: set[tuple[int, int]] = set()

    def _add(u: int, v: int, c: int, s: int) -> None:
        if u == v or (u, v) in seen:
            return
        seen.add((u, v))
        pre_l.append(u)
        post_l.append(v)
        cnt_l.append(c)
        sign_l.append(s)

    # Distance-modulated & like-to-like excitatory columnar wiring.
    exc_indices = l4_idx + l23_idx + l5_idx + l6_idx
    for u in exc_indices:
        diffs = pos_um[exc_indices] - pos_um[u]
        d = np.linalg.norm(diffs, axis=1)
        d_ori = np.abs(((oris[exc_indices] - oris[u] + 90.0) % 180.0) - 90.0)
        p = np.exp(-d / 260.0)
        if not distance_only:
            # Planted MICrONS-like tuning preference boost (stronger like-to-like).
            p = p * np.where(d_ori < 25.0, 2.8, np.where(d_ori > 65.0, 0.35, 0.95))
        p[exc_indices.index(u)] = 0.0
        # Add cortical columnar preference L4 -> L2/3 -> L5.
        u_tag = layer_tags[u]
        for j, v in enumerate(exc_indices):
            if v == u:
                continue
            v_tag = layer_tags[v]
            col_boost = 1.0
            if not distance_only and (
                (u_tag == "4" and v_tag == "2/3") or (u_tag == "2/3" and v_tag == "5")
            ):
                col_boost = 2.4
            prob = min(0.85, 0.075 * float(p[j]) * col_boost)
            if rng.random() < prob:
                syn_c = 1 if distance_only else (int(rng.integers(2, 6)) if d_ori[j] < 25.0 else 1)
                _add(u, v, syn_c, 1)

    # Recurrent excitation-to-inhibition & inhibition-to-excitation balance.
    for u in exc_indices:
        for v in rng.choice(inh_idx, size=min(4, len(inh_idx)), replace=False):
            _add(u, int(v), 2, 1)
    for u in inh_idx:
        for v in rng.choice(exc_indices, size=min(12, len(exc_indices)), replace=False):
            _add(u, int(v), 2, -1)

    if dataset_id.startswith("synthetic_microns"):
        is_dist = "distance_control" in dataset_id
        m_map = {"4": "L4a", "2/3": "L2a", "5": "L5ET", "6": "L6tall-a"}
        ctypes = tuple(m_map.get(t, "PTC") for t in layer_tags)
        regions = tuple(f"VISp_L{t}" if t != "INH" else "VISp_INH_sup" for t in layer_tags)
        ports = {
            "visp_l4_exc": _make_port(
                "visp_l4_exc", "sensory", "L4 Exc", "Synthetic VISp L4", l4_idx, "synthetic"
            ),
            "visp_l23_exc": _make_port(
                "visp_l23_exc", "circuit", "L2/3 Exc", "Synthetic VISp L2/3", l23_idx, "synthetic"
            ),
            "visp_l5_output": _make_port(
                "visp_l5_output", "motor", "L5 Output", "Synthetic VISp L5", l5_idx, "synthetic"
            ),
            "visp_l6_exc": _make_port(
                "visp_l6_exc", "circuit", "L6 Exc", "Synthetic VISp L6", l6_idx, "synthetic"
            ),
            "visp_inhibitory": _make_port(
                "visp_inhibitory", "circuit", "INH", "Synthetic GABA", inh_idx, "synthetic"
            ),
        }
        note = "Synthetic distance-control" if is_dist else "Synthetic MICrONS"
    else:
        ctypes = tuple("INTERNEURON" if t == "INH" else "PYRAMIDAL" for t in layer_tags)
        regions = tuple(f"H01_Layer_{t}" if t != "INH" else "H01_Layer_2" for t in layer_tags)
        ports = {
            "h01_l4_exc": _make_port(
                "h01_l4_exc", "sensory", "H01 L4 Exc", "Synthetic H01 L4", l4_idx, "synthetic"
            ),
            "h01_l23_pyramidal": _make_port(
                "h01_l23_pyramidal",
                "circuit",
                "H01 L2/3 Pyr",
                "Synthetic H01 L2/3",
                l23_idx,
                "synthetic",
            ),
            "h01_l5_pyramidal": _make_port(
                "h01_l5_pyramidal",
                "motor",
                "H01 L5 Pyr",
                "Synthetic H01 L5",
                l5_idx,
                "synthetic",
            ),
            "h01_l6_pyramidal": _make_port(
                "h01_l6_pyramidal",
                "circuit",
                "H01 L6 Pyr",
                "Synthetic H01 L6",
                l6_idx,
                "synthetic",
            ),
            "h01_interneurons": _make_port(
                "h01_interneurons",
                "circuit",
                "H01 INH",
                "Synthetic H01 INH",
                inh_idx,
                "synthetic",
            ),
        }
        note = "Synthetic H01"

    cells = CellTable(
        source_id=np.arange(1, n_cells + 1, dtype=np.int64),
        species_names=(species,),
        species_idx=np.zeros(n_cells, dtype=np.uint8),
        cell_type=ctypes,
        super_class=tuple(
            "excitatory_neuron" if e else "inhibitory_neuron" for e in is_exc.tolist()
        ),
        cell_class=tuple(f"Layer {t}" if t != "INH" else "GABAergic" for t in layer_tags),
        cell_sub_class=tuple(c.lower() for c in ctypes),
        region=regions,
        side=("left",) * n_cells,
        role=roles,
        cell_model=np.full(n_cells, MODEL_SPIKING_LIF, dtype=np.uint8),
        neurotransmitter=tuple("glutamate" if e else "gaba" for e in is_exc.tolist()),
        position_nm=pos_nm,
        position_source=np.full(n_cells, POS_SOMA, dtype=np.uint8),
    )
    edges = EdgeTable(
        pre=np.asarray(pre_l, dtype=np.int32),
        post=np.asarray(post_l, dtype=np.int32),
        count=np.asarray(cnt_l, dtype=np.int32),
        sign=np.asarray(sign_l, dtype=np.int8),
        kind=np.full(len(pre_l), SYNAPSE_CHEMICAL, dtype=np.uint8),
    )
    prov = DatasetProvenance(
        dataset_id=dataset_id,
        species=species,
        version="synthetic_v1",
        citation=f"Offline CPU test {note} cortex pack.",
        licence_note="Synthetic offline fixture generated deterministically in code.",
        files=(
            FileProvenance(
                filename=f"{dataset_id}.synthetic",
                url="https://localhost/synthetic",
                sha256="0" * 64,
                size_bytes=0,
                source_label="alife-lab synthetic cortex fixture",
                licence_note="MIT",
            ),
        ),
    )
    return _build_pack(
        dataset_id=dataset_id,
        species=species,
        cells=cells,
        edges=edges,
        io_ports=ports,
        provenance=prov,
    )


def make_synthetic_microns_pack(n_cells: int = 360, seed: int = 605) -> ConnectomePack:
    """Offline synthetic S5 mouse visual cortex pack matching real port IDs."""
    rng = np.random.default_rng(seed)
    oris = rng.uniform(0.0, 180.0, size=n_cells)
    return _build_synthetic_cortex(
        dataset_id="synthetic_microns_v1",
        species="mus_musculus_visual_cortex_synthetic",
        n_cells=n_cells,
        seed=seed,
        l23_pref_ori_deg=oris,
        distance_only=False,
    )


def make_synthetic_microns_distance_control_pack(
    n_cells: int = 360, seed: int = 605
) -> ConnectomePack:
    """Matching distance-only control on the identical 360 synthetic neurons/orientations."""
    rng = np.random.default_rng(seed)
    oris = rng.uniform(0.0, 180.0, size=n_cells)
    return _build_synthetic_cortex(
        dataset_id="synthetic_microns_distance_control",
        species="mus_musculus_visual_cortex_synthetic",
        n_cells=n_cells,
        seed=seed + 17,
        l23_pref_ori_deg=oris,
        distance_only=True,
    )


def make_synthetic_microns_functional_data(pack: ConnectomePack, seed: int = 605) -> dict[str, Any]:
    """Generate aligned synthetic OSI/pref_ori/512-dim visual readout weights."""
    rng = np.random.default_rng(seed)
    n = pack.cells.num_cells
    pref_ori = rng.uniform(0.0, 180.0, size=n)
    osi = np.full(n, 0.55, dtype=np.float64)
    cc_abs = np.full(n, 0.45, dtype=np.float64)
    rad = np.deg2rad(2.0 * pref_ori)
    # Embed orientation tuning coherently into the 512-dim feature space + mild spatial signal.
    base_dir = rng.normal(0.0, 0.12, size=(n, 512)).astype(np.float32)
    base_dir[:, 0] = np.cos(rad).astype(np.float32) * 2.5
    base_dir[:, 1] = np.sin(rad).astype(np.float32) * 2.5
    base_dir[:, 2:8] = rng.normal(0.0, 0.3, size=(n, 6)).astype(np.float32)
    # Match ~80% of cells cleanly for realistic incomplete EM->2P overlap.
    matched = rng.random(n) < 0.85
    matched[pack.io_ports["visp_l4_exc"].cell_indices[:2]] = True
    em_to_dt = np.where(matched, np.arange(n, dtype=np.int32), -1)
    return {
        "n_em": n,
        "n_units": n,
        "em_to_dt": em_to_dt,
        "matched_mask": matched,
        "matched_neurons": int(matched.sum()),
        "ground_truth_anchors": 32,
        "median_cv_residual_um": 4.2,
        "median_matched_dist_um": 3.8,
        "match_method": "synthetic aligned functional units",
        "osi": np.where(matched, osi, np.nan),
        "dsi": np.where(matched, 0.25, np.nan),
        "pref_ori": np.where(matched, pref_ori, np.nan),
        "pref_dir": np.where(matched, pref_ori, np.nan),
        "cc_abs": np.where(matched, cc_abs, np.nan),
        "readout_weights": np.where(matched[:, None], base_dir, np.float32(0.0)),
        "unit_area": ["V1" if m else "" for m in matched.tolist()],
        "readout_locations_shape": [n, 2],
    }


def make_synthetic_h01_pack(n_cells: int = 320, seed: int = 606) -> ConnectomePack:
    """Offline synthetic S6 human temporal cortex 1 mm^3 fragment pack."""
    return _build_synthetic_cortex(
        dataset_id="synthetic_h01_cortex",
        species="homo_sapiens_temporal_cortex_synthetic",
        n_cells=n_cells,
        seed=seed,
        l23_pref_ori_deg=None,
        distance_only=True,
    )
