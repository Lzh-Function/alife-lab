"""Connectome-seeded recurrent microcircuit brains for ``civilization_world`` (ADR 0058).

Builds 16-neuron canonical biological motifs directly from ALife Lab's offline connectome packs
(Drosophila Mushroom Body ``make_synthetic_mb_pack`` and C. elegans 302-neuron command circuit
``make_synthetic_celegans_302_pack``), plus exact degree-preserving shuffled-wiring null controls
using ``make_shuffled_csr``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import numpy.typing as npt

from alife_lab.connectome.celegans import make_synthetic_celegans_302_pack
from alife_lab.connectome.lif import make_synthetic_mb_pack
from alife_lab.connectome.schema import (
    SYNAPSE_CHEMICAL,
    SYNAPSE_GAP_JUNCTION,
    CSRGraph,
    EdgeTable,
)

F64 = npt.NDArray[np.float64]

MOTIF_SIZE = 16
N_IN = 16
N_ACT = 7

_WORM_MOTIF_NEURONS: tuple[str, ...] = (
    "ASEL",
    "ASER",
    "AWCL",
    "AWCR",
    "ASHL",
    "ASHR",
    "AIYL",
    "AIYR",
    "AIBL",
    "AIBR",
    "AVBL",
    "AVBR",
    "AVAL",
    "AVAR",
    "SMDDL",
    "SMDDR",
)

_WORM_ROLES: tuple[str, ...] = (
    "sensory",
    "sensory",
    "sensory",
    "sensory",
    "sensory",
    "sensory",
    "interneuron",
    "interneuron",
    "interneuron",
    "interneuron",
    "command",
    "command",
    "command",
    "command",
    "motor",
    "motor",
)

_FLY_MOTIF_NEURONS: tuple[str, ...] = (
    "PN_FoodL",
    "PN_FoodR",
    "PN_OreA",
    "PN_OreB",
    "KC_1",
    "KC_2",
    "KC_3",
    "KC_4",
    "APL",
    "MBON11",
    "MBON01",
    "PPL101",
    "PAM01",
    "DN_Left",
    "DN_Fwd",
    "DN_Act",
)

_FLY_ROLES: tuple[str, ...] = (
    "sensory",
    "sensory",
    "sensory",
    "sensory",
    "kc",
    "kc",
    "kc",
    "kc",
    "inhibitory",
    "mbon",
    "mbon",
    "dan",
    "dan",
    "motor",
    "motor",
    "motor",
)


@dataclass(frozen=True)
class ConnectomeMotif:
    """Compact recurrent connectome microcircuit shared across a civilization population."""

    source: str  # "drosophila_mb" | "celegans_command"
    shuffled: bool
    shuffle_seed: int
    neuron_names: tuple[str, ...]
    neuron_roles: tuple[str, ...]
    w_chem: F64  # (16, 16) presynaptic -> postsynaptic normalized chemical weights
    g_gap: F64  # (16, 16) symmetric non-negative gap-junction conductances
    gap_deg: F64  # (16,) row sum of g_gap for fast ohmic Laplacian
    sensory_gate: F64  # (16, 16) sensory-feature -> neuron structural gain mask
    motor_gate: F64  # (16, 7) neuron -> action structural gain mask
    chem_edge_count: int
    gap_edge_count: int
    pack_digest: str


def _csr_to_dense(csr: CSRGraph) -> F64:
    n = csr.num_cells
    mat = np.zeros((n, n), dtype=np.float64)
    for pre in range(n):
        s, e = int(csr.indptr[pre]), int(csr.indptr[pre + 1])
        for k in range(s, e):
            mat[pre, int(csr.post[k])] += float(csr.signed_weight[k])
    return mat


def _normalize_spectral(mat: F64, target_radius: float = 0.85) -> F64:
    if not np.any(mat):
        return mat.copy()
    eigs = np.linalg.eigvals(mat)
    rad = float(np.max(np.abs(eigs)))
    if rad > 1e-8:
        return (mat * (target_radius / rad)).astype(np.float64)
    mx = float(np.max(np.abs(mat)))
    return (mat * (target_radius / mx)).astype(np.float64) if mx > 1e-8 else mat.copy()


def _shuffle_directed_chem(chem_edges: EdgeTable, seed: int) -> EdgeTable:
    """Strict simple-graph Maslov-Sneppen directed double-edge swap shuffle.

    Preserves exact total edge count, exact per-node out-degree and in-degree, exact per-source
    sign/weight multiset (Dale's law), and enforces zero self-loops and zero parallel duplicates.
    """
    edges: list[tuple[int, int, int, int]] = []
    edge_set: set[tuple[int, int]] = set()
    for u, v, c, s in zip(
        chem_edges.pre, chem_edges.post, chem_edges.count, chem_edges.sign, strict=True
    ):
        ui, vi = int(u), int(v)
        if ui == vi or (ui, vi) in edge_set:
            continue
        edge_set.add((ui, vi))
        edges.append((ui, vi, int(c), int(s)))

    m = len(edges)
    if m < 2:
        return chem_edges

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xC4E301]))
    # Maslov-Sneppen directed swaps: (u1->v1, u2->v2) => (u1->v2, u2->v1)
    # Each swap keeps u1's outgoing (count, sign) and u2's outgoing (count, sign) on their
    # original presynaptic neurons while preserving every node's in-degree and out-degree.
    for _ in range(m * 24):
        ia, ib = rng.choice(m, size=2, replace=False)
        u1, v1, c1, s1 = edges[int(ia)]
        u2, v2, c2, s2 = edges[int(ib)]
        if u1 in (u2, v2) or v1 == v2 or u2 == v1:
            continue
        if (u1, v2) in edge_set or (u2, v1) in edge_set:
            continue
        edge_set.remove((u1, v1))
        edge_set.remove((u2, v2))
        edge_set.add((u1, v2))
        edge_set.add((u2, v1))
        edges[int(ia)] = (u1, v2, c1, s1)
        edges[int(ib)] = (u2, v1, c2, s2)

    return EdgeTable(
        pre=np.asarray([e[0] for e in edges], dtype=np.int32),
        post=np.asarray([e[1] for e in edges], dtype=np.int32),
        count=np.asarray([e[2] for e in edges], dtype=np.int32),
        sign=np.asarray([e[3] for e in edges], dtype=np.int8),
        kind=np.full(m, SYNAPSE_CHEMICAL, dtype=np.uint8),
    )


def _shuffle_symmetric_gap(g_gap: F64, seed: int) -> F64:
    """Strict simple-graph Maslov-Sneppen shuffle for symmetric gap-junction conductances."""
    n = g_gap.shape[0]
    edges: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(g_gap[i, j])
            if w > 0.0:
                edges.append((i, j, w))
    if len(edges) < 2:
        return g_gap.copy()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x6A9104]))
    adj = g_gap.copy()
    np.fill_diagonal(adj, 0.0)
    # Maslov-Sneppen symmetric double-edge swaps preserving exact degrees, weight multiset,
    # symmetry, and enforcing zero self-loops and zero duplicate edges.
    for _ in range(len(edges) * 24):
        ia, ib = rng.choice(len(edges), size=2, replace=False)
        u, v, wa = edges[int(ia)]
        x, y, wb = edges[int(ib)]
        if len({u, v, x, y}) < 4:
            continue
        if rng.random() < 0.5:
            x, y = y, x
        if u == y or x == v or adj[u, y] > 0.0 or adj[x, v] > 0.0:
            continue
        adj[u, v] = adj[v, u] = 0.0
        adj[x, y] = adj[y, x] = 0.0
        adj[u, y] = adj[y, u] = wa
        adj[x, v] = adj[v, x] = wb
        edges[int(ia)] = (min(u, y), max(u, y), wa)
        edges[int(ib)] = (min(x, v), max(x, v), wb)
    return adj


def _build_drosophila_mb_raw() -> tuple[EdgeTable, F64, F64, F64, str]:
    """Embed canonical ``make_synthetic_mb_pack`` inside a 16-neuron fly MB + DN motif."""
    pack = make_synthetic_mb_pack()
    pre_list: list[int] = []
    post_list: list[int] = []
    cnt_list: list[int] = []
    sign_list: list[int] = []

    # 1. Exact edges from make_synthetic_mb_pack() mapped cleanly into indices 4..12:
    # pack 0..3 (KCs) -> 4..7, pack 4 (MBON11) -> 9, pack 5 (MBON01) -> 10,
    # pack 6 (PPL101) -> 11, pack 7 (PAM01) -> 12.
    mb_map = {0: 4, 1: 5, 2: 6, 3: 7, 4: 9, 5: 10, 6: 11, 7: 12}
    for u, v, c, s in zip(
        pack.edges.pre, pack.edges.post, pack.edges.count, pack.edges.sign, strict=True
    ):
        pre_list.append(mb_map[int(u)])
        post_list.append(mb_map[int(v)])
        cnt_list.append(int(c))
        sign_list.append(int(s))

    # 2. Projection neurons (0..3) -> Kenyon cells (4..7) divergent excitatory expansion
    pn_kc = [
        (0, 4, 120, 1),
        (0, 5, 80, 1),
        (1, 5, 120, 1),
        (1, 6, 80, 1),
        (2, 6, 120, 1),
        (2, 7, 80, 1),
        (3, 7, 120, 1),
        (3, 4, 80, 1),
    ]
    # 3. Canonical APL GABAergic feedback normalization across all 4 KCs (neuron 8)
    apl_edges = [
        (4, 8, 90, 1),
        (5, 8, 90, 1),
        (6, 8, 90, 1),
        (7, 8, 90, 1),
        (8, 4, 110, -1),
        (8, 5, 110, -1),
        (8, 6, 110, -1),
        (8, 7, 110, -1),
    ]
    # 4. MBON11 (approach, 9) / MBON01 (avoidance, 10) + Lateral Horn PN -> Descending premotor
    dn_edges = [
        (9, 14, 140, 1),  # approach promotes forward/forage
        (9, 15, 110, 1),  # approach promotes skilled action / building
        (10, 13, 130, 1),  # avoidance promotes turning/escape
        (10, 14, 90, -1),  # avoidance suppresses straight approach
        (0, 13, 85, 1),  # left food -> turn left
        (1, 13, 85, -1),  # right food -> turn right
        (0, 14, 65, 1),
        (1, 14, 65, 1),
        (2, 15, 75, 1),  # ore -> gather/craft
        (3, 15, 75, 1),
    ]
    for u, v, c, s in pn_kc + apl_edges + dn_edges:
        pre_list.append(u)
        post_list.append(v)
        cnt_list.append(c)
        sign_list.append(s)

    chem_edges = EdgeTable(
        pre=np.asarray(pre_list, dtype=np.int32),
        post=np.asarray(post_list, dtype=np.int32),
        count=np.asarray(cnt_list, dtype=np.int32),
        sign=np.asarray(sign_list, dtype=np.int8),
        kind=np.full(len(pre_list), SYNAPSE_CHEMICAL, dtype=np.uint8),
    )
    g_gap = np.zeros((MOTIF_SIZE, MOTIF_SIZE), dtype=np.float64)

    # Structural sensory & motor port masks (weak background 0.15 so evolution can still adapt)
    s_gate = np.full((N_IN, MOTIF_SIZE), 0.15, dtype=np.float64)
    # Food L/C/R -> PN_FoodL/R (0, 1)
    s_gate[[0, 1], 0] = 1.0
    s_gate[[1, 2], 1] = 1.0
    # Ores & inventory -> PN_OreA/B (2, 3)
    s_gate[[3, 5], 2] = 1.0
    s_gate[[4, 6], 3] = 1.0
    # Roads, structures, ruins, skills -> KCs (4..7) & PAM01 reward (12)
    s_gate[[8, 9, 10, 11, 12], 4:8] = 0.75
    s_gate[[7, 11, 12], 12] = 1.0
    # Climate harshness & energy stress -> PPL101 punishment (11)
    s_gate[[7, 13, 14], 11] = 1.0
    s_gate[15, :] = 0.5  # bias channel

    m_gate = np.full((MOTIF_SIZE, N_ACT), 0.15, dtype=np.float64)
    # MBONs + DNs dominate action readout
    m_gate[[9, 10, 13, 14, 15], :] = 1.0
    m_gate[4:8, 3:7] = 0.45  # KCs also contribute to skilled / cultural actions
    return chem_edges, g_gap, s_gate, m_gate, pack.pack_digest


def _build_celegans_command_raw() -> tuple[EdgeTable, F64, F64, F64, str]:
    """Extract canonical 16-neuron chemotaxis + AVB/AVA command motif from C. elegans 302 pack."""
    pack = make_synthetic_celegans_302_pack()
    cell_names = list(pack.cells.cell_type)
    orig_to_local = {cell_names.index(name): i for i, name in enumerate(_WORM_MOTIF_NEURONS)}

    pre_list: list[int] = []
    post_list: list[int] = []
    cnt_list: list[int] = []
    sign_list: list[int] = []
    g_gap = np.zeros((MOTIF_SIZE, MOTIF_SIZE), dtype=np.float64)

    for u, v, c, s, k in zip(
        pack.edges.pre,
        pack.edges.post,
        pack.edges.count,
        pack.edges.sign,
        pack.edges.kind,
        strict=True,
    ):
        ui, vi = int(u), int(v)
        if ui not in orig_to_local or vi not in orig_to_local:
            continue
        lu, lv = orig_to_local[ui], orig_to_local[vi]
        if lu == lv:
            continue
        if int(k) == SYNAPSE_GAP_JUNCTION:
            g_gap[lu, lv] += float(abs(c))
            g_gap[lv, lu] += float(abs(c))
        else:
            pre_list.append(lu)
            post_list.append(lv)
            cnt_list.append(int(abs(c)))
            sign_list.append(int(s) if int(s) != 0 else 1)

    if np.any(g_gap):
        g_gap = (g_gap / float(np.max(g_gap))) * 0.25

    chem_edges = EdgeTable(
        pre=np.asarray(pre_list, dtype=np.int32),
        post=np.asarray(post_list, dtype=np.int32),
        count=np.asarray(cnt_list, dtype=np.int32),
        sign=np.asarray(sign_list, dtype=np.int8),
        kind=np.full(len(pre_list), SYNAPSE_CHEMICAL, dtype=np.uint8),
    )

    s_gate = np.full((N_IN, MOTIF_SIZE), 0.15, dtype=np.float64)
    # ASE/AWC bilateral chemosensory (0..3) sense food & ores
    s_gate[np.ix_([0, 1, 3, 5], [0, 2])] = 1.0
    s_gate[np.ix_([1, 2, 4, 6], [1, 3])] = 1.0
    # ASH nociception/stress (4, 5) senses climate harshness & steep elevation
    s_gate[[9, 13, 14], 4:6] = 1.0
    # AIY/AIB interneurons (6..9) integrate roads, structures, ruins, skills
    s_gate[[7, 8, 10, 11, 12], 6:10] = 0.8
    s_gate[15, :] = 0.5

    m_gate = np.full((MOTIF_SIZE, N_ACT), 0.15, dtype=np.float64)
    # Command interneurons AVB/AVA (10..13) + SMD head motor neurons (14..15) drive actions
    m_gate[10:16, :] = 1.0
    m_gate[6:10, 3:7] = 0.45
    return chem_edges, g_gap, s_gate, m_gate, pack.pack_digest


@lru_cache(maxsize=64)
def build_connectome_motif(
    source: str,
    *,
    shuffled: bool = False,
    seed: int = 0,
) -> ConnectomeMotif:
    """Build (and cache) an intact or degree-preserving shuffled 16-neuron connectome motif."""
    if source == "celegans_command":
        chem_edges, g_gap, s_gate, m_gate, digest = _build_celegans_command_raw()
        names = _WORM_MOTIF_NEURONS
        roles = _WORM_ROLES
    elif source == "drosophila_mb":
        chem_edges, g_gap, s_gate, m_gate, digest = _build_drosophila_mb_raw()
        names = _FLY_MOTIF_NEURONS
        roles = _FLY_ROLES
    else:
        raise ValueError(f"unknown connectome_source {source!r}")

    if shuffled:
        chem_eff = _shuffle_directed_chem(chem_edges, int(seed))
        csr = chem_eff.to_csr(MOTIF_SIZE)
        g_gap_eff = _shuffle_symmetric_gap(g_gap, int(seed))
    else:
        csr = chem_edges.to_csr(MOTIF_SIZE)
        g_gap_eff = g_gap.copy()

    w_raw = _csr_to_dense(csr)
    w_chem = _normalize_spectral(w_raw, target_radius=0.88)
    gap_deg = np.sum(g_gap_eff, axis=1)
    chem_count = int(csr.post.shape[0])
    gap_count = int(np.count_nonzero(np.triu(g_gap_eff, k=1)))

    return ConnectomeMotif(
        source=source,
        shuffled=bool(shuffled),
        shuffle_seed=int(seed),
        neuron_names=names,
        neuron_roles=roles,
        w_chem=w_chem,
        g_gap=g_gap_eff,
        gap_deg=gap_deg,
        sensory_gate=s_gate,
        motor_gate=m_gate,
        chem_edge_count=chem_count,
        gap_edge_count=gap_count,
        pack_digest=digest,
    )


def step_connectome_brain(
    brain_v: F64,
    sensors: F64,
    w1: F64,
    b1: F64,
    motif: ConnectomeMotif,
    *,
    substeps: int = 3,
    alpha: float = 0.45,
) -> F64:
    """Advance vectorized (n, 16) recurrent connectome membrane state across ``substeps``."""
    if brain_v.shape[0] == 0:
        return brain_v
    # Sensory drive passes through both heritable weights and motif's structural sensory port mask
    w1_gated = w1 * motif.sensory_gate[None, :, :]
    i_sens = np.einsum("ni,nih->nh", sensors, w1_gated) + b1
    v = brain_v.copy()
    has_gap = motif.gap_edge_count > 0
    for _ in range(substeps):
        syn = np.tanh(v) @ motif.w_chem
        if has_gap:
            gap_cur = (v @ motif.g_gap) - v * motif.gap_deg[None, :]
            drive = i_sens + syn + gap_cur
        else:
            drive = i_sens + syn
        v = (1.0 - alpha) * v + alpha * np.tanh(drive)
    return v


def compute_brain_telemetry(
    brain_v: F64,
    dw2: F64,
    motif: ConnectomeMotif | None,
) -> dict[str, Any]:
    """Compute passive population neural activity, synchrony, plasticity, and per-neuron summary."""
    n = int(brain_v.shape[0])
    if n == 0:
        per_neuron = [0.0] * MOTIF_SIZE
        return {
            "brain_mean_activity": 0.0,
            "brain_synchrony": 0.0,
            "brain_plasticity_norm": 0.0,
            "brain_wiring_intact": 1.0 if (motif is not None and not motif.shuffled) else 0.0,
            "per_neuron_mean": per_neuron,
        }

    mean_act = float(np.mean(np.abs(brain_v)))
    # Population neural coherence: ratio of variance of mean neuron trace to mean individual var
    pop_mean = np.mean(brain_v, axis=0)
    var_pop = float(np.var(pop_mean))
    var_ind = float(np.mean(np.var(brain_v, axis=1)))
    synchrony = float(np.clip(var_pop / max(1e-6, var_ind), 0.0, 1.0)) if var_ind > 1e-6 else 0.0
    plast_norm = float(np.mean(np.linalg.norm(dw2.reshape(n, -1), axis=1)))
    intact = 1.0 if (motif is not None and not motif.shuffled) else 0.0
    per_neuron = [round(float(x), 4) for x in pop_mean]
    return {
        "brain_mean_activity": mean_act,
        "brain_synchrony": synchrony,
        "brain_plasticity_norm": plast_norm,
        "brain_wiring_intact": intact,
        "per_neuron_mean": per_neuron,
    }
