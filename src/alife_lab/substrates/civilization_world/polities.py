"""Emergent polities, cultural emblems (symbol vectors), and social norms (ADR 0059)."""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from alife_lab.core.spec import CivilizationWorldExperiment
from alife_lab.substrates.civilization_world.structures import (
    ChronicleEvent,
    Structure,
    append_chronicle,
    periodic_dist2,
)

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

MIN_POLITY_MEMBERS = 5
POLITY_CLUSTER_RADIUS = 5.5
SOCIAL_INTERACTION_RADIUS = 5.5
POLITY_CLUSTER_INTERVAL = 20

# Regular-simplex proto-emblems in the 3D subspace orthogonal to neutral [0.5, 0.5, 0.5, 0.5].
# Each pair has exact cosine similarity -1/3, exact unit norm, and exact dot product 0.0 with
# neutral newborn vectors [0.5, 0.5, 0.5, 0.5].
_SQRT12 = math.sqrt(12.0)
QUADRANT_PROTO_EMBLEMS: F64 = (
    np.asarray(
        [
            [+3.0, -1.0, -1.0, -1.0],
            [-1.0, +3.0, -1.0, -1.0],
            [-1.0, -1.0, +3.0, -1.0],
            [-1.0, -1.0, -1.0, +3.0],
        ],
        dtype=np.float64,
    )
    / _SQRT12
)


def normalize_symbols(vecs: F64) -> F64:
    """Unit-normalize (n, 4) cultural emblem vectors with neutral [0.5, 0.5, 0.5, 0.5] fallback."""
    arr = np.asarray(vecs, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape((0, 4))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = norms > 1e-12
    out = np.where(safe, arr / np.where(safe, norms, 1.0), 0.5)
    return out.astype(np.float64, copy=False)


def seed_initial_symbols(
    xs: F64,
    ys: F64,
    w: float,
    h: float,
    allow_symbols: bool,
    rng: np.random.Generator,
) -> F64:
    """Seed tick-0 cultural emblems (quadrant proto-emblems + noise when enabled, else neutral)."""
    n = int(xs.size)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if not allow_symbols:
        return np.full((n, 4), 0.5, dtype=np.float64)
    qx = (xs >= 0.5 * w).astype(np.int64)
    qy = (ys >= 0.5 * h).astype(np.int64)
    q_idx = qx + 2 * qy
    base = QUADRANT_PROTO_EMBLEMS[q_idx]
    noisy = base + rng.normal(0.0, 0.14, size=(n, 4))
    return normalize_symbols(noisy)


def seed_initial_norms(n: int, allow_norms: bool, rng: np.random.Generator) -> F64:
    """Seed tick-0 personal social norms [sharing, civic, trust, sanction] in [0, 1]."""
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if not allow_norms:
        return np.full((n, 4), 0.5, dtype=np.float64)
    return np.clip(rng.normal(0.5, 0.14, size=(n, 4)), 0.05, 0.95)


def emblem_vec_to_rgb(vec: F64 | tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Deterministically map a 4D unit cultural emblem vector to a crisp RGB triple in [0, 1]."""
    v0, v1, v2, v3 = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3])
    dx = v0 - v2
    dy = v1 - v3
    mag = math.hypot(dx, dy)
    if mag < 0.08:
        return (0.58, 0.62, 0.70)
    hue = (math.atan2(dy, dx) / (2.0 * math.pi)) % 1.0
    sat = min(0.92, max(0.58, 0.58 + 0.28 * min(1.0, mag)))
    val = min(0.96, max(0.76, 0.80 + 0.14 * (0.5 + 0.5 * math.tanh(v0 + v1 - v2 - v3))))
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (float(r), float(g), float(b))


def emblem_vec_to_hex(vec: F64 | tuple[float, float, float, float]) -> str:
    """Format a 4D unit cultural emblem vector as ``#RRGGBB``."""
    r, g, b = emblem_vec_to_rgb(vec)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def hex_to_rgb(hex_str: str) -> tuple[float, float, float]:
    """Parse ``#RRGGBB`` into an RGB float triple in [0, 1]."""
    s = hex_str.lstrip("#")
    if len(s) != 6:
        return (0.6, 0.65, 0.72)
    return (
        int(s[0:2], 16) / 255.0,
        int(s[2:4], 16) / 255.0,
        int(s[4:6], 16) / 255.0,
    )


@dataclass
class Polity:
    """Emergent spatial-cultural polity cluster tracked across ticks."""

    polity_id: int
    founded_tick: int
    member_count: int
    centroid_x: float
    centroid_y: float
    emblem_vec: tuple[float, float, float, float]
    emblem_hex: str
    mean_norms: tuple[float, float, float, float]

    def to_json(self) -> dict[str, Any]:
        return {
            "polity_id": int(self.polity_id),
            "founded_tick": int(self.founded_tick),
            "member_count": int(self.member_count),
            "centroid_x": float(self.centroid_x),
            "centroid_y": float(self.centroid_y),
            "emblem_vec": [float(v) for v in self.emblem_vec],
            "emblem_hex": str(self.emblem_hex),
            "mean_norms": [float(v) for v in self.mean_norms],
        }

    def to_inspect_dict(self) -> dict[str, Any]:
        return {
            "polity_id": int(self.polity_id),
            "member_count": int(self.member_count),
            "centroid_x": round(float(self.centroid_x), 2),
            "centroid_y": round(float(self.centroid_y), 2),
            "emblem_hex": str(self.emblem_hex),
            "mean_norms": {
                "sharing": round(float(self.mean_norms[0]), 4),
                "civic": round(float(self.mean_norms[1]), 4),
                "trust": round(float(self.mean_norms[2]), 4),
                "sanction": round(float(self.mean_norms[3]), 4),
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Polity:
        ev = data.get("emblem_vec", [0.5, 0.5, 0.5, 0.5])
        mn = data.get("mean_norms", [0.5, 0.5, 0.5, 0.5])
        emblem_tuple = (float(ev[0]), float(ev[1]), float(ev[2]), float(ev[3]))
        norms_tuple = (float(mn[0]), float(mn[1]), float(mn[2]), float(mn[3]))
        return cls(
            polity_id=int(data["polity_id"]),
            founded_tick=int(data.get("founded_tick", 0)),
            member_count=int(data["member_count"]),
            centroid_x=float(data["centroid_x"]),
            centroid_y=float(data["centroid_y"]),
            emblem_vec=emblem_tuple,
            emblem_hex=str(data.get("emblem_hex") or emblem_vec_to_hex(emblem_tuple)),
            mean_norms=norms_tuple,
        )


def _toroidal_d2_matrix(xs: F64, ys: F64, w: float, h: float) -> F64:
    dx = ((xs[:, None] - xs[None, :] + 0.5 * w) % w) - 0.5 * w
    dy = ((ys[:, None] - ys[None, :] + 0.5 * h) % h) - 0.5 * h
    return dx * dx + dy * dy


def _toroidal_centroid(xs: F64, ys: F64, w: float, h: float) -> tuple[float, float]:
    ax = (2.0 * math.pi / w) * xs
    ay = (2.0 * math.pi / h) * ys
    cx = (math.atan2(float(np.mean(np.sin(ax))), float(np.mean(np.cos(ax)))) % (2.0 * math.pi)) * (
        w / (2.0 * math.pi)
    )
    cy = (math.atan2(float(np.mean(np.sin(ay))), float(np.mean(np.cos(ay)))) % (2.0 * math.pi)) * (
        h / (2.0 * math.pi)
    )
    return float(cx % w), float(cy % h)


def partner_acceptance(
    sym_i: F64,
    sym_j: F64,
    trust: float,
    symbols_enabled: bool,
    norms_enabled: bool,
) -> float:
    """Return interaction acceptance probability in [0, 1] gated by emblem similarity and trust."""
    if not symbols_enabled or not norms_enabled:
        return 1.0
    cos_sim = float(np.dot(sym_i, sym_j))
    sim01 = max(0.0, min(1.0, 0.5 * (cos_sim + 1.0)))
    return float(max(0.0, min(1.0, sim01 + (1.0 - sim01) * trust)))


def step_social_dynamics(
    xs: F64,
    ys: F64,
    energy: F64,
    symbol_vec: F64,
    norms: F64,
    polity_id: I64,
    structures: list[Structure],
    exp: CivilizationWorldExperiment,
    norms_on: bool,
    symbols_on: bool,
    rng_tx: np.random.Generator,
) -> tuple[int, int]:
    """Run one tick of in-world norm actions (sharing, sanction) and cultural drift/assimilation.

    Returns ``(new_altruistic_transfers, new_sanction_events)``. Never mutates conserved resource
    grids (energy transfers preserve citizen energy and leave the material ledger residual at 0).
    """
    n = int(xs.size)
    if n < 2 or (not norms_on and not symbols_on):
        return 0, 0

    sc = exp.dynamics.effective_social()
    w, h = exp.world.width, exp.world.height
    d2 = _toroidal_d2_matrix(xs, ys, w, h)
    r2 = SOCIAL_INTERACTION_RADIUS * SOCIAL_INTERACTION_RADIUS
    nbr_mask = (d2 > 0.0) & (d2 <= r2)
    cos_mat = symbol_vec @ symbol_vec.T

    transfers = 0
    sanctions = 0

    # 1. Altruistic energy sharing (norms[:, 0] = sharing, gated by emblem similarity + trust)
    if norms_on and sc.sharing_fraction > 0.0:
        donors = np.flatnonzero((energy > 7.5) & (norms[:, 0] > 0.35)).tolist()
        needy_mask = energy < 3.5
        if donors and bool(np.any(needy_mask)):
            for i in donors:
                cand = np.flatnonzero(nbr_mask[i] & needy_mask)
                if cand.size == 0:
                    continue
                # Pick nearest needy citizen
                j = int(cand[int(np.argmin(d2[i, cand]))])
                acc = partner_acceptance(
                    symbol_vec[i], symbol_vec[j], float(norms[i, 2]), symbols_on, True
                )
                willingness = float(norms[i, 0]) * acc
                if rng_tx.random() < willingness:
                    surplus = max(0.0, float(energy[i]) - 6.0)
                    gift = min(sc.sharing_fraction * surplus, max(0.0, float(energy[i]) - 5.5))
                    if gift > 0.0:
                        energy[i] -= gift
                        energy[j] += gift
                        transfers += 1
                        needy_mask[j] = energy[j] < 3.5
                        # Reciprocity: recipient shifts gently toward donor's sharing norm & emblem
                        norms[j, 0] = min(0.98, float(norms[j, 0]) + 0.35 * sc.norm_drift_rate)
                        if symbols_on:
                            blended = (1.0 - sc.symbol_drift_rate) * symbol_vec[
                                j
                            ] + sc.symbol_drift_rate * symbol_vec[i]
                            norm_b = float(np.linalg.norm(blended))
                            if norm_b > 1e-12:
                                symbol_vec[j] = blended / norm_b

    # 2. Costly peer sanctioning of stingy free-riders (norms[:, 3] = sanction)
    if norms_on and sc.sanction_cost > 0.0:
        punishers = np.flatnonzero(
            (norms[:, 3] > 0.56) & (energy > 3.2 + sc.sanction_cost)
        ).tolist()
        freerider_mask = (energy > 5.0) & (norms[:, 0] < 0.46)
        if punishers and bool(np.any(freerider_mask)):
            for i in punishers:
                cand = np.flatnonzero(nbr_mask[i] & freerider_mask)
                if cand.size == 0:
                    continue
                j = int(cand[int(np.argmin(d2[i, cand]))])
                if rng_tx.random() < 0.55 * float(norms[i, 3]):
                    cost = min(sc.sanction_cost, max(0.0, float(energy[i]) - 0.5))
                    energy[i] -= cost
                    penalty = min(2.0 * sc.sanction_cost, max(0.0, float(energy[j]) - 0.5))
                    energy[j] -= penalty
                    norms[j, 0] = min(0.98, float(norms[j, 0]) + max(0.04, sc.norm_drift_rate))
                    sanctions += 1
                    freerider_mask[j] = (energy[j] > 5.0) and (norms[j, 0] < 0.46)

    # 3. Local cultural emblem assimilation & slow drift (when allow_symbols is True)
    # Bounded-confidence cultural dynamics (Axelrod / Deffuant-Weisbuch):
    # - Neutral/unaffiliated newcomers socialize into their nearest local community.
    # - Emblemed citizens assimilate with culturally compatible neighbors (cos > 0.25) and
    #   maintain crisp cultural boundaries against strongly dissimilar out-groups (cos < 0.0),
    #   preventing trivial diffusion into a single grey average while allowing organic splits.
    if symbols_on and sc.symbol_drift_rate > 0.0:
        # Identify near-neutral / unaffiliated citizens (e.g. freshly born children)
        neutral_ref = np.full(4, 0.5, dtype=np.float64)
        neutral_dot = symbol_vec @ neutral_ref
        is_newcomer = (polity_id < 0) | (neutral_dot > 0.85)

        # In-group bounded-confidence weights for established citizens
        in_w = np.where(nbr_mask & (cos_mat > 0.25), np.maximum(0.0, cos_mat) ** 2, 0.0)
        # Out-group boundary contrast (gentle repulsion against orthogonal/opposing emblems)
        out_w = np.where(nbr_mask & (cos_mat < 0.0), 0.12, 0.0)
        # Newcomer socialization weights: strongly prefer nearest established neighbors
        est_mask = (~is_newcomer)[None, :]
        dist_w = np.where(nbr_mask, 1.0 / (1.0 + d2), 0.0)
        new_w = np.where(est_mask, dist_w * 4.0, dist_w * 0.5)

        w_pos = np.where(is_newcomer[:, None], new_w, in_w)
        pos_sum = w_pos.sum(axis=1)
        has_pos = pos_sum > 1e-12
        if bool(np.any(has_pos)):
            avg_pos = (w_pos[has_pos] @ symbol_vec) / pos_sum[has_pos, None]
            rate = np.where(
                is_newcomer, min(0.45, sc.symbol_drift_rate * 4.5), sc.symbol_drift_rate * 0.75
            )
            r_col = rate[has_pos, None]
            symbol_vec[has_pos] = (1.0 - r_col) * symbol_vec[has_pos] + r_col * avg_pos

        # Mild boundary-marking contrast for established citizens meeting opposing emblems
        out_sum = out_w.sum(axis=1)
        has_out = (~is_newcomer) & (out_sum > 1e-12)
        if bool(np.any(has_out)):
            avg_out = (out_w[has_out] @ symbol_vec) / out_sum[has_out, None]
            symbol_vec[has_out] -= (0.18 * sc.symbol_drift_rate) * avg_out

        # Mild cultural drift enables long-horizon cultural divergence and polity splits
        symbol_vec[:] = normalize_symbols(
            symbol_vec + rng_tx.normal(0.0, sc.symbol_drift_rate * 0.10, size=(n, 4))
        )

    # 4. Local social norm assimilation & drift (when norms_on is True)
    if norms_on and sc.norm_drift_rate > 0.0:
        if symbols_on:
            norm_w = np.where(nbr_mask & (cos_mat > 0.20), np.maximum(0.0, cos_mat), 0.0)
            # Fallback to nearest neighbors for unaffiliated newcomers
            fallback_w = np.where(nbr_mask, 1.0 / (1.0 + d2), 0.0)
            norm_w = np.where((norm_w.sum(axis=1) > 1e-12)[:, None], norm_w, fallback_w)
        else:
            norm_w = nbr_mask.astype(np.float64)
        row_sum = norm_w.sum(axis=1)
        has_nbr = row_sum > 1e-12
        if bool(np.any(has_nbr)):
            avg_norms = (norm_w[has_nbr] @ norms) / row_sum[has_nbr, None]
            boost = np.where(polity_id < 0, 2.5, 1.0)
            rate = np.clip(sc.norm_drift_rate * 0.40 * boost, 0.0, 0.45)[:, None]
            norms[has_nbr] = (1.0 - rate[has_nbr]) * norms[has_nbr] + rate[has_nbr] * avg_norms
        # Subtle local ecological/institutional feedback (purely local, no external reward)
        if structures:
            sx = np.asarray([s.x for s in structures], dtype=np.float64)
            sy = np.asarray([s.y for s in structures], dtype=np.float64)
            sdx = ((xs[:, None] - sx[None, :] + 0.5 * w) % w) - 0.5 * w
            sdy = ((ys[:, None] - sy[None, :] + 0.5 * h) % h) - 0.5 * h
            near_s = np.min(sdx * sdx + sdy * sdy, axis=1) <= 25.0
            norms[near_s, 1] += 0.03 * sc.norm_drift_rate
        norms[:] = np.clip(
            norms + rng_tx.normal(0.0, sc.norm_drift_rate * 0.14, size=(n, 4)),
            0.02,
            0.98,
        )

    return transfers, sanctions


def cluster_polities(
    xs: F64,
    ys: F64,
    symbol_vec: F64,
    norms: F64,
    polity_id: I64,
    prev_polities: list[Polity],
    next_polity_id: int,
    exp: CivilizationWorldExperiment,
    tick: int,
    era: int,
    chronicle: list[ChronicleEvent],
    next_event_id: int,
    *,
    log_events: bool = True,
) -> tuple[list[Polity], int, int]:
    """Detect spatial-cultural polity clusters, preserving IDs across ticks & logging chronicle."""
    sc = exp.dynamics.effective_social()
    n = int(xs.size)
    if not sc.allow_polities or n < MIN_POLITY_MEMBERS:
        polity_id[:] = -1
        if log_events and prev_polities:
            for prev in prev_polities:
                next_event_id = append_chronicle(
                    chronicle,
                    next_event_id,
                    tick,
                    era,
                    "polity_dissolved",
                    {
                        "polity_id": int(prev.polity_id),
                        "age_ticks": max(0, int(tick - prev.founded_tick)),
                    },
                )
        return [], next_polity_id, next_event_id

    w, h = exp.world.width, exp.world.height
    d2 = _toroidal_d2_matrix(xs, ys, w, h)
    cos_mat = symbol_vec @ symbol_vec.T
    adj = (d2 <= POLITY_CLUSTER_RADIUS * POLITY_CLUSTER_RADIUS) & (
        cos_mat >= sc.polity_cluster_threshold
    )
    np.fill_diagonal(adj, False)

    # Centroid-coherent spatial-cultural clustering (prevents single-linkage chaining across
    # opposing emblems): seed from densest unassigned citizens and grow through spatial-emblem
    # neighbors that remain cosine-aligned (>= threshold) with the cluster's running mean emblem.
    degree = np.sum(adj, axis=1)
    order = sorted(range(n), key=lambda idx: (-int(degree[idx]), idx))
    assigned = np.zeros(n, dtype=np.bool_)
    clusters: list[list[int]] = []
    thresh = float(sc.polity_cluster_threshold)
    for seed_idx in order:
        if assigned[seed_idx] or degree[seed_idx] == 0:
            continue
        comp = [seed_idx]
        sym_sum = symbol_vec[seed_idx].copy()
        in_comp = np.zeros(n, dtype=np.bool_)
        in_comp[seed_idx] = True
        queue = [seed_idx]
        q_pos = 0
        while q_pos < len(queue):
            u = queue[q_pos]
            q_pos += 1
            mean_norm = float(np.linalg.norm(sym_sum))
            mean_unit = sym_sum / mean_norm if mean_norm > 1e-12 else symbol_vec[seed_idx]
            cand = np.flatnonzero(adj[u] & (~assigned) & (~in_comp)).tolist()
            for v in cand:
                if float(np.dot(symbol_vec[v], mean_unit)) >= thresh:
                    in_comp[v] = True
                    comp.append(v)
                    sym_sum += symbol_vec[v]
                    queue.append(v)
        if len(comp) >= MIN_POLITY_MEMBERS:
            for v in comp:
                assigned[v] = True
            clusters.append(comp)

    # Precompute candidate cluster summaries
    cand_info: list[dict[str, Any]] = []
    prev_pid_arr = polity_id.copy()
    for comp in clusters:
        idx = np.asarray(comp, dtype=np.int64)
        cx, cy = _toroidal_centroid(xs[idx], ys[idx], w, h)
        mean_sym = np.mean(symbol_vec[idx], axis=0)
        sym_norm = float(np.linalg.norm(mean_sym))
        unit_sym = (mean_sym / sym_norm) if sym_norm > 1e-12 else np.full(4, 0.5, dtype=np.float64)
        emblem_tuple = (
            float(unit_sym[0]),
            float(unit_sym[1]),
            float(unit_sym[2]),
            float(unit_sym[3]),
        )
        m_norms = np.mean(norms[idx], axis=0)
        norms_tuple = (
            float(m_norms[0]),
            float(m_norms[1]),
            float(m_norms[2]),
            float(m_norms[3]),
        )
        # Tally previous polity IDs among members to detect continuations and splits
        prev_counts: dict[int, int] = {}
        for pid_val in prev_pid_arr[idx].tolist():
            if pid_val >= 0:
                prev_counts[int(pid_val)] = prev_counts.get(int(pid_val), 0) + 1
        cand_info.append(
            {
                "idx": idx,
                "members": len(comp),
                "cx": cx,
                "cy": cy,
                "unit_sym": unit_sym,
                "emblem_tuple": emblem_tuple,
                "emblem_hex": emblem_vec_to_hex(emblem_tuple),
                "norms_tuple": norms_tuple,
                "prev_counts": prev_counts,
            }
        )

    # Greedy matching of previous polities to candidate clusters for ID continuity
    matched_prev: dict[int, int] = {}  # prev_polity_id -> cand_idx
    matched_cand: dict[int, Polity] = {}  # cand_idx -> prev Polity
    score_pairs: list[tuple[float, int, Polity]] = []
    for ci, c in enumerate(cand_info):
        for prev in prev_polities:
            e_sim = float(np.dot(c["unit_sym"], np.asarray(prev.emblem_vec, dtype=np.float64)))
            dist = math.sqrt(
                periodic_dist2(c["cx"], c["cy"], prev.centroid_x, prev.centroid_y, w, h)
            )
            overlap = c["prev_counts"].get(prev.polity_id, 0) / max(
                1, min(c["members"], prev.member_count)
            )
            if (e_sim >= 0.45 and dist <= 14.0) or overlap >= 0.35:
                score = 2.0 * overlap + e_sim - 0.04 * dist
                score_pairs.append((score, ci, prev))
    score_pairs.sort(key=lambda t: t[0], reverse=True)
    for _score, ci, prev in score_pairs:
        if ci in matched_cand or prev.polity_id in matched_prev:
            continue
        matched_cand[ci] = prev
        matched_prev[prev.polity_id] = ci

    # Build new Polity list, detecting splits, new emergences, and dissolutions
    new_polities: list[Polity] = []
    polity_id[:] = -1
    for ci, c in enumerate(cand_info):
        if ci in matched_cand:
            prev = matched_cand[ci]
            pid = prev.polity_id
            founded = prev.founded_tick
        else:
            pid = next_polity_id
            next_polity_id += 1
            founded = tick
            # Check if this cluster split off from an existing matched parent polity
            parent_pid: int | None = None
            if c["prev_counts"]:
                top_prev, top_cnt = max(c["prev_counts"].items(), key=lambda kv: kv[1])
                if top_prev in matched_prev and top_cnt >= max(2, int(0.25 * c["members"])):
                    parent_pid = top_prev
            if log_events:
                if parent_pid is not None:
                    next_event_id = append_chronicle(
                        chronicle,
                        next_event_id,
                        tick,
                        era,
                        "polity_split",
                        {
                            "parent_polity_id": int(parent_pid),
                            "child_polity_id": int(pid),
                            "members": int(c["members"]),
                            "emblem_hex": str(c["emblem_hex"]),
                        },
                    )
                else:
                    next_event_id = append_chronicle(
                        chronicle,
                        next_event_id,
                        tick,
                        era,
                        "polity_emerged",
                        {
                            "polity_id": int(pid),
                            "members": int(c["members"]),
                            "emblem_hex": str(c["emblem_hex"]),
                        },
                    )

        polity_id[c["idx"]] = pid
        new_polities.append(
            Polity(
                polity_id=pid,
                founded_tick=founded,
                member_count=int(c["members"]),
                centroid_x=float(c["cx"]),
                centroid_y=float(c["cy"]),
                emblem_vec=c["emblem_tuple"],
                emblem_hex=str(c["emblem_hex"]),
                mean_norms=c["norms_tuple"],
            )
        )

    if log_events:
        for prev in prev_polities:
            if prev.polity_id not in matched_prev:
                next_event_id = append_chronicle(
                    chronicle,
                    next_event_id,
                    tick,
                    era,
                    "polity_dissolved",
                    {
                        "polity_id": int(prev.polity_id),
                        "age_ticks": max(0, int(tick - prev.founded_tick)),
                    },
                )

    new_polities.sort(key=lambda p: (-p.member_count, p.polity_id))
    return new_polities, next_polity_id, next_event_id


def compute_social_metrics(
    symbol_vec: F64,
    norms: F64,
    polities: list[Polity],
    altruistic_transfers: int,
    sanction_events: int,
    symbols_on: bool,
) -> dict[str, float]:
    """Compute the 9 passive polity/emblem/norm metrics for ``civilization_world``."""
    n = int(symbol_vec.shape[0])
    polity_count = float(len(polities))
    largest_share = float(max((p.member_count for p in polities), default=0) / n) if n > 0 else 0.0
    if n >= 2 and symbols_on:
        mean_vec = np.mean(symbol_vec, axis=0)
        resultant = float(np.linalg.norm(mean_vec))
        polarization = float(np.clip(1.0 - resultant, 0.0, 1.0))
    else:
        polarization = 0.0

    if n > 0:
        gen_mean = float(np.mean(norms[:, 0]))
        civic_mean = float(np.mean(norms[:, 1]))
        trust_mean = float(np.mean(norms[:, 2]))
        sanction_mean = float(np.mean(norms[:, 3]))
    else:
        gen_mean = 0.5
        civic_mean = 0.5
        trust_mean = 0.5
        sanction_mean = 0.5

    return {
        "polity_count": polity_count,
        "largest_polity_share": largest_share,
        "cultural_polarization": polarization,
        "norm_generosity_mean": gen_mean,
        "norm_civic_mean": civic_mean,
        "norm_trust_mean": trust_mean,
        "norm_sanction_mean": sanction_mean,
        "altruistic_transfers": float(altruistic_transfers),
        "sanction_events": float(sanction_events),
    }
