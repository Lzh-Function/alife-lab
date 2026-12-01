"""SoA citizen container and vectorized neural controller with strict 3-layer separation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from alife_lab.core.spec import CivilizationWorldExperiment
from alife_lab.substrates.civilization_world.brain import ConnectomeMotif, step_connectome_brain
from alife_lab.substrates.civilization_world.ecology import CivEcologyField, ClimateSnapshot
from alife_lab.substrates.civilization_world.polities import (
    seed_initial_norms,
    seed_initial_symbols,
)
from alife_lab.substrates.civilization_world.structures import (
    Ruin,
    Structure,
    nearest_structure_features,
)
from alife_lab.substrates.cultural_world.memory import SkillSlot

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

N_IN = 16
N_ACT = 7
ACTION_NAMES = (
    "left",
    "forward",
    "right",
    "gather",
    "apply_skill",
    "build_or_maintain",
    "social_or_excavate",
)


@dataclass
class CivAgents:
    """Citizens separating heritable genotype, non-heritable lifetime state, and cultural skills."""

    ids: I64
    parent: I64
    birth: I64
    age: I64
    x: F64
    y: F64
    heading: F64
    # Genotype layer (heritable)
    w1: F64  # (n, N_IN, H)
    b1: F64  # (n, H)
    w2: F64  # (n, H, N_ACT)
    b2: F64  # (n, N_ACT)
    gene_lr: F64
    gene_social: F64
    # Lifetime layer (NEVER inherited by offspring)
    energy: F64
    inv_a: F64
    inv_b: F64
    dw2: F64
    rbase: F64
    brain_v: F64  # (n, H) recurrent connectome membrane state (reset to 0 at birth)
    # Cultural layer (ONLY populated by invention, excavation, or explicit transmission)
    symbol_vec: F64  # (n, 4) unit cultural emblem vector (reset to neutral [0.5]*4 at birth)
    norms: F64  # (n, 4) [sharing, civic, trust, sanction] in [0, 1] (reset to 0.5 at birth)
    polity_id: I64  # (n,) emergent polity cluster ID (-1 unaffiliated; reset to -1 at birth)
    skills: list[list[SkillSlot]]

    @property
    def n(self) -> int:
        return int(self.ids.size)

    def array_fields(self) -> dict[str, npt.NDArray[Any]]:
        return {
            "ids": self.ids,
            "parent": self.parent,
            "birth": self.birth,
            "age": self.age,
            "x": self.x,
            "y": self.y,
            "heading": self.heading,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
            "gene_lr": self.gene_lr,
            "gene_social": self.gene_social,
            "energy": self.energy,
            "inv_a": self.inv_a,
            "inv_b": self.inv_b,
            "dw2": self.dw2,
            "rbase": self.rbase,
            "brain_v": self.brain_v,
            "symbol_vec": self.symbol_vec,
            "norms": self.norms,
            "polity_id": self.polity_id,
        }

    def take(self, idx: Any) -> CivAgents:
        arrs = {k: v[idx] for k, v in self.array_fields().items()}
        if isinstance(idx, np.ndarray) and idx.dtype == np.bool_:
            sel = np.flatnonzero(idx).tolist()
        else:
            sel = np.asarray(idx, dtype=np.int64).tolist()
        skills_sub = [[SkillSlot(**sl.to_json()) for sl in self.skills[int(i)]] for i in sel]
        return CivAgents(**arrs, skills=skills_sub)

    @staticmethod
    def concat(parts: list[CivAgents]) -> CivAgents:
        keys = parts[0].array_fields().keys()
        arrs = {k: np.concatenate([p.array_fields()[k] for p in parts], axis=0) for k in keys}
        skills: list[list[SkillSlot]] = []
        for p in parts:
            skills.extend(p.skills)
        return CivAgents(**arrs, skills=skills)


def init_agents(
    exp: CivilizationWorldExperiment,
    rng_birth: np.random.Generator,
    start_id: int = 0,
    count: int | None = None,
    border_spawn: bool = False,
    birth_tick: int = 0,
) -> CivAgents:
    n = exp.initialization.count if count is None else int(count)
    h = exp.dynamics.controller.hidden_units
    w, ht = exp.world.width, exp.world.height
    if border_spawn:
        # Migrant band arrives near an outer edge of the world
        side = int(rng_birth.integers(0, 4))
        if side == 0:
            xs = rng_birth.uniform(0.0, 0.15 * w, size=n)
            ys = rng_birth.uniform(0.0, ht, size=n)
        elif side == 1:
            xs = rng_birth.uniform(0.85 * w, w, size=n)
            ys = rng_birth.uniform(0.0, ht, size=n)
        elif side == 2:
            xs = rng_birth.uniform(0.0, w, size=n)
            ys = rng_birth.uniform(0.0, 0.15 * ht, size=n)
        else:
            xs = rng_birth.uniform(0.0, w, size=n)
            ys = rng_birth.uniform(0.85 * ht, ht, size=n)
    else:
        xs = rng_birth.uniform(0.0, w, size=n)
        ys = rng_birth.uniform(0.0, ht, size=n)

    scale1 = 1.0 / math.sqrt(N_IN)
    scale2 = 1.0 / math.sqrt(h)
    w1 = rng_birth.normal(0.0, scale1, size=(n, N_IN, h))
    b1 = np.zeros((n, h), dtype=np.float64)
    w2 = rng_birth.normal(0.0, scale2, size=(n, h, N_ACT))
    b2 = np.zeros((n, N_ACT), dtype=np.float64)
    # Gentle initial action priors so naive citizens explore, gather, build, and interact.
    b2[:, 1] = 0.25  # forward
    b2[:, 3] = 0.35  # gather
    b2[:, 4] = 0.20  # apply_skill
    b2[:, 5] = 0.10  # build_or_maintain
    b2[:, 6] = 0.20  # social_or_excavate

    sc = exp.dynamics.effective_social()
    symbol_vec = seed_initial_symbols(xs, ys, w, ht, sc.allow_symbols, rng_birth)
    norms = seed_initial_norms(n, sc.allow_norms, rng_birth)
    polity_id = np.full(n, -1, dtype=np.int64)

    return CivAgents(
        ids=np.arange(start_id, start_id + n, dtype=np.int64),
        parent=np.full(n, -1, dtype=np.int64),
        birth=np.full(n, birth_tick, dtype=np.int64),
        age=np.zeros(n, dtype=np.int64),
        x=xs,
        y=ys,
        heading=rng_birth.uniform(0.0, 2.0 * math.pi, size=n),
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        gene_lr=np.full(n, exp.dynamics.controller.learning_rate, dtype=np.float64),
        gene_social=np.clip(rng_birth.normal(0.55, 0.15, size=n), 0.05, 1.0),
        energy=np.full(n, exp.dynamics.initial_energy, dtype=np.float64),
        inv_a=np.zeros(n, dtype=np.float64),
        inv_b=np.zeros(n, dtype=np.float64),
        dw2=np.zeros((n, h, N_ACT), dtype=np.float64),
        rbase=np.zeros(n, dtype=np.float64),
        brain_v=np.zeros((n, h), dtype=np.float64),
        symbol_vec=symbol_vec,
        norms=norms,
        polity_id=polity_id,
        skills=[[] for _ in range(n)],
    )


def make_offspring(
    parents: CivAgents,
    idx: npt.NDArray[np.int64],
    exp: CivilizationWorldExperiment,
    tick: int,
    start_id: int,
    rng_birth: np.random.Generator,
) -> CivAgents:
    """Spawn offspring copying ONLY heritable genome (lifetime dw2 and skills start empty)."""
    k = int(idx.size)
    h = parents.w1.shape[2]
    sigma = exp.dynamics.controller.mutation_sigma if exp.dynamics.genetic_evolution else 0.0
    w1 = parents.w1[idx].copy()
    b1 = parents.b1[idx].copy()
    w2 = parents.w2[idx].copy()
    b2 = parents.b2[idx].copy()
    gene_lr = parents.gene_lr[idx].copy()
    gene_social = parents.gene_social[idx].copy()
    if sigma > 0.0:
        w1 += rng_birth.normal(0.0, sigma, size=w1.shape)
        b1 += rng_birth.normal(0.0, sigma, size=b1.shape)
        w2 += rng_birth.normal(0.0, sigma, size=w2.shape)
        b2 += rng_birth.normal(0.0, sigma, size=b2.shape)
        gene_lr = np.clip(gene_lr + rng_birth.normal(0.0, 0.01, size=k), 0.0, 2.0)
        gene_social = np.clip(gene_social + rng_birth.normal(0.0, 0.05, size=k), 0.05, 1.0)
    ang = rng_birth.uniform(0.0, 2.0 * math.pi, size=k)
    x = (parents.x[idx] + 0.65 * np.cos(ang)) % exp.world.width
    y = (parents.y[idx] + 0.65 * np.sin(ang)) % exp.world.height
    child_energy = 0.5 * parents.energy[idx]
    parents.energy[idx] -= child_energy
    return CivAgents(
        ids=np.arange(start_id, start_id + k, dtype=np.int64),
        parent=parents.ids[idx].copy(),
        birth=np.full(k, tick, dtype=np.int64),
        age=np.zeros(k, dtype=np.int64),
        x=x,
        y=y,
        heading=ang,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        gene_lr=gene_lr,
        gene_social=gene_social,
        energy=child_energy,
        inv_a=np.zeros(k, dtype=np.float64),
        inv_b=np.zeros(k, dtype=np.float64),
        dw2=np.zeros((k, h, N_ACT), dtype=np.float64),
        rbase=np.zeros(k, dtype=np.float64),
        brain_v=np.zeros((k, h), dtype=np.float64),
        symbol_vec=np.full((k, 4), 0.5, dtype=np.float64),
        norms=np.full((k, 4), 0.5, dtype=np.float64),
        polity_id=np.full(k, -1, dtype=np.int64),
        skills=[[] for _ in range(k)],
    )


def grid_cells(
    x: F64, y: F64, exp: CivilizationWorldExperiment
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    r = exp.world.resolution
    ix = np.floor(x / exp.world.width * r).astype(np.int64) % r
    iy = np.floor(y / exp.world.height * r).astype(np.int64) % r
    return ix, iy


def compute_sensors(
    agents: CivAgents,
    eco: CivEcologyField,
    structures: list[Structure],
    ruins: list[Ruin],
    climate: ClimateSnapshot,
    exp: CivilizationWorldExperiment,
) -> F64:
    """Compute (n, 16) local sensory inputs (food, terrain, roads, ores, climate, structures)."""
    n = agents.n
    if n == 0:
        return np.zeros((0, N_IN), dtype=np.float64)
    w, ht = exp.world.width, exp.world.height
    r = exp.world.resolution
    ecfg = exp.dynamics.ecology
    probe = 1.6
    ix, iy = grid_cells(agents.x, agents.y, exp)

    def _sample(field_arr: F64, ang_off: float, cap: float) -> F64:
        px = (agents.x + probe * np.cos(agents.heading + ang_off)) % w
        py = (agents.y + probe * np.sin(agents.heading + ang_off)) % ht
        jx = np.floor(px / w * r).astype(np.int64) % r
        jy = np.floor(py / ht * r).astype(np.int64) % r
        return field_arr[jy, jx] / max(1e-6, cap)

    near_struct, near_ruin = nearest_structure_features(
        agents.x, agents.y, structures, ruins, w, ht, sense_range=8.0
    )
    has_skill = np.asarray([1.0 if sl else 0.0 for sl in agents.skills], dtype=np.float64)

    feats = np.empty((n, N_IN), dtype=np.float64)
    feats[:, 0] = _sample(eco.food, +0.6, ecfg.food_capacity)
    feats[:, 1] = _sample(eco.food, 0.0, ecfg.food_capacity)
    feats[:, 2] = _sample(eco.food, -0.6, ecfg.food_capacity)
    feats[:, 3] = eco.material_a[iy, ix] / max(1e-6, ecfg.material_a_capacity)
    feats[:, 4] = eco.material_b[iy, ix] / max(1e-6, ecfg.material_b_capacity)
    feats[:, 5] = np.tanh(agents.inv_a / 2.0)
    feats[:, 6] = np.tanh(agents.inv_b / 2.0)
    feats[:, 7] = np.tanh(agents.energy / max(1.0, exp.dynamics.reproduce_threshold))
    feats[:, 8] = has_skill
    feats[:, 9] = eco.elevation[iy, ix]
    feats[:, 10] = eco.road[iy, ix]
    feats[:, 11] = near_struct
    feats[:, 12] = near_ruin
    feats[:, 13] = climate.fertility_mult - 1.0
    feats[:, 14] = climate.temp_index
    feats[:, 15] = 1.0
    return feats


def choose_actions(
    agents: CivAgents,
    sensors: F64,
    rng_policy: np.random.Generator,
    motif: ConnectomeMotif | None = None,
) -> tuple[npt.NDArray[np.int64], F64, F64]:
    """Vectorized MLP or recurrent connectome motif policy returning (actions, hidden, probs)."""
    n = agents.n
    if n == 0:
        h = agents.w1.shape[2]
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, h), dtype=np.float64),
            np.zeros((0, N_ACT), dtype=np.float64),
        )
    if motif is not None:
        hidden = step_connectome_brain(
            agents.brain_v, sensors, agents.w1, agents.b1, motif, substeps=3, alpha=0.45
        )
        agents.brain_v = hidden
        w_eff = (agents.w2 + agents.dw2) * motif.motor_gate[None, :, :]
    else:
        hidden = np.tanh(np.einsum("ni,nih->nh", sensors, agents.w1) + agents.b1)
        agents.brain_v = hidden
        w_eff = agents.w2 + agents.dw2
    logits = np.einsum("nh,nha->na", hidden, w_eff) + agents.b2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(np.clip(logits, -20.0, 20.0))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng_policy.random(n)[:, None]
    actions = np.argmax(u <= cdf, axis=1).astype(np.int64)
    return actions, hidden, probs


def apply_lifetime_learning(
    agents: CivAgents,
    hidden: F64,
    probs: F64,
    actions: npt.NDArray[np.int64],
    delta_energy: F64,
    exp: CivilizationWorldExperiment,
) -> None:
    """In-world energy-delta REINFORCE plasticity updating non-heritable ``dw2``."""
    if not exp.dynamics.lifetime_learning or agents.n == 0:
        return
    adv = delta_energy - agents.rbase
    agents.rbase = 0.90 * agents.rbase + 0.10 * delta_energy
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(agents.n), actions] = 1.0
    grad_logits = (one_hot - probs) * (agents.gene_lr * adv)[:, None]
    agents.dw2 = np.clip(
        agents.dw2 + np.einsum("nh,na->nha", hidden, grad_logits),
        -3.5,
        3.5,
    )
