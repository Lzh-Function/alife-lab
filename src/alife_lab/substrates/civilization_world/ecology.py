"""Terrain geography, multi-epoch climate cycles, emergent road fields, and exact mass ledger."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from alife_lab.core.spec import CivilizationWorldExperiment

F64 = npt.NDArray[np.float64]
RESOURCES = ("food", "material_a", "material_b")
CLIMATE_EPOCHS = ("temperate", "abundance", "drought", "ice_age", "mineral_surge")


@dataclass(frozen=True)
class ClimateSnapshot:
    epoch: str
    fertility_mult: float
    metabolism_mult: float
    mineral_mult: float
    temp_index: float  # [-1.0 cold .. +1.0 hot]
    phase: float  # [0, 1)


@dataclass
class CivResourceLedger:
    """Accounting: initial + inflow == field + inv + structures + ruins + consumed + decayed."""

    initial: dict[str, float] = field(
        default_factory=lambda: {"food": 0.0, "material_a": 0.0, "material_b": 0.0}
    )
    inflow: dict[str, float] = field(
        default_factory=lambda: {"food": 0.0, "material_a": 0.0, "material_b": 0.0}
    )
    consumed: dict[str, float] = field(
        default_factory=lambda: {"food": 0.0, "material_a": 0.0, "material_b": 0.0}
    )
    decayed: dict[str, float] = field(
        default_factory=lambda: {"food": 0.0, "material_a": 0.0, "material_b": 0.0}
    )

    def to_json(self) -> dict[str, dict[str, float]]:
        return {
            "initial": dict(self.initial),
            "inflow": dict(self.inflow),
            "consumed": dict(self.consumed),
            "decayed": dict(self.decayed),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> CivResourceLedger:
        return cls(
            initial={k: float(v) for k, v in data["initial"].items()},
            inflow={k: float(v) for k, v in data["inflow"].items()},
            consumed={k: float(v) for k, v in data["consumed"].items()},
            decayed={k: float(v) for k, v in data["decayed"].items()},
        )


@dataclass
class CivEcologyField:
    elevation: F64  # [0, 1] static terrain elevation
    road: F64  # [0, 1] emergent trail/road wear
    food: F64
    material_a: F64
    material_b: F64
    ledger: CivResourceLedger

    def grid(self, kind: str) -> F64:
        if kind == "food":
            return self.food
        if kind == "material_a":
            return self.material_a
        if kind == "material_b":
            return self.material_b
        raise ValueError(f"unknown resource kind {kind!r}")


def _generate_elevation(r: int, roughness: float, rng_env: np.random.Generator) -> F64:
    """Deterministic periodic multi-harmonic topography with fertile valleys & mineral ridges."""
    if roughness <= 0.0:
        return np.full((r, r), 0.35, dtype=np.float64)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, r, endpoint=False),
        np.linspace(0.0, 2.0 * math.pi, r, endpoint=False),
        indexing="ij",
    )
    elev = np.zeros((r, r), dtype=np.float64)
    weights = ((1, 1, 0.55), (2, 1, 0.30), (1, 2, 0.25), (3, 2, 0.15))
    for fx, fy, amp in weights:
        phx = float(rng_env.uniform(0.0, 2.0 * math.pi))
        phy = float(rng_env.uniform(0.0, 2.0 * math.pi))
        elev += amp * np.sin(fx * xx + phx) * np.cos(fy * yy + phy)
    lo, hi = float(elev.min()), float(elev.max())
    elev = (elev - lo) / (hi - lo) if hi - lo > 1e-9 else np.full((r, r), 0.5, dtype=np.float64)
    return np.clip(0.35 + roughness * (elev - 0.5), 0.0, 1.0)


def _biome_masks(r: int, elevation: F64, interdependent: bool) -> tuple[F64, F64, F64]:
    """Return (fertility_mask, mask_a, mask_b) coupling valleys to food and ridges to ores."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, r, endpoint=False),
        np.linspace(0.0, 1.0, r, endpoint=False),
        indexing="ij",
    )
    # Lowlands are fertile; highlands are richer in minerals.
    fertility = np.clip(1.25 - 0.85 * elevation, 0.2, 1.25)
    ridge_boost = 0.55 + 0.75 * elevation
    if interdependent:
        west = (0.04 + 0.96 * np.maximum(0.0, np.cos(2.0 * math.pi * (xx - 0.25)))) * ridge_boost
        east = (0.04 + 0.96 * np.maximum(0.0, np.cos(2.0 * math.pi * (xx - 0.75)))) * ridge_boost
        return fertility, np.clip(west, 0.03, 1.4), np.clip(east, 0.03, 1.4)
    mask_a = (
        0.5 + 0.5 * np.cos(2.0 * math.pi * (xx - 0.25)) * np.cos(2.0 * math.pi * (yy - 0.25))
    ) * ridge_boost
    mask_b = (
        0.5 + 0.5 * np.cos(2.0 * math.pi * (xx - 0.75)) * np.cos(2.0 * math.pi * (yy - 0.75))
    ) * ridge_boost
    return fertility, np.clip(mask_a, 0.05, 1.4), np.clip(mask_b, 0.05, 1.4)


def compute_climate(
    tick: int,
    exp: CivilizationWorldExperiment,
    phase_offset: float = 0.0,
    climate_override: str | None = None,
) -> ClimateSnapshot:
    """Compute current climate epoch & ecological multipliers deterministically."""
    period = max(40, int(exp.world.epoch_period))
    phase = float(((tick / period) + phase_offset) % 1.0)
    if climate_override is not None:
        epoch = climate_override
    elif exp.world.climate_mode == "stationary":
        epoch = "temperate"
    else:
        # Two incommensurate harmonics produce rich, non-repetitive macro-climate cycles.
        theta1 = 2.0 * math.pi * ((tick / period) + phase_offset)
        theta2 = 2.0 * math.pi * ((tick / (period * 1.6180339887)) + 0.37 * phase_offset)
        temp_signal = 0.65 * math.sin(theta1) + 0.35 * math.cos(theta2)
        tectonic_signal = math.sin(theta2 + 0.9)
        if temp_signal <= -0.52:
            epoch = "ice_age"
        elif temp_signal >= 0.58:
            epoch = "drought"
        elif tectonic_signal >= 0.62 and abs(temp_signal) < 0.45:
            epoch = "mineral_surge"
        elif temp_signal >= 0.12:
            epoch = "abundance"
        else:
            epoch = "temperate"

    if epoch == "abundance":
        return ClimateSnapshot("abundance", 1.42, 0.90, 1.05, 0.30, phase)
    if epoch == "drought":
        return ClimateSnapshot("drought", 0.38, 1.24, 1.15, 0.85, phase)
    if epoch == "ice_age":
        return ClimateSnapshot("ice_age", 0.28, 1.42, 0.85, -0.90, phase)
    if epoch == "mineral_surge":
        return ClimateSnapshot("mineral_surge", 0.92, 1.02, 1.65, 0.05, phase)
    return ClimateSnapshot("temperate", 1.00, 1.00, 1.00, 0.00, phase)


def init_ecology(exp: CivilizationWorldExperiment, rng_env: np.random.Generator) -> CivEcologyField:
    r = exp.world.resolution
    eco = exp.dynamics.ecology
    elevation = _generate_elevation(r, exp.world.terrain_roughness, rng_env)
    fertility, mask_a, mask_b = _biome_masks(r, elevation, eco.interdependent_biomes)
    noise = 0.85 + 0.30 * rng_env.random((r, r))
    food = np.clip(0.55 * eco.food_capacity * fertility * noise, 0.0, eco.food_capacity)
    mat_a = np.clip(0.62 * eco.material_a_capacity * mask_a, 0.0, eco.material_a_capacity)
    mat_b = np.clip(0.62 * eco.material_b_capacity * mask_b, 0.0, eco.material_b_capacity)
    road = np.zeros((r, r), dtype=np.float64)
    ledger = CivResourceLedger(
        initial={
            "food": float(food.sum()),
            "material_a": float(mat_a.sum()),
            "material_b": float(mat_b.sum()),
        }
    )
    return CivEcologyField(
        elevation=elevation,
        road=road,
        food=food,
        material_a=mat_a,
        material_b=mat_b,
        ledger=ledger,
    )


def step_ecology(
    field_state: CivEcologyField,
    exp: CivilizationWorldExperiment,
    climate: ClimateSnapshot,
    rng_env: np.random.Generator,
) -> None:
    """Update terrain resource fields and road weathering with exact ledger accounting."""
    r = exp.world.resolution
    eco = exp.dynamics.ecology
    fertility, mask_a, mask_b = _biome_masks(r, field_state.elevation, eco.interdependent_biomes)

    # Slowly migrating seasonal food wave over valleys
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, r, endpoint=False),
        np.linspace(0.0, 1.0, r, endpoint=False),
        indexing="ij",
    )
    shift = climate.phase
    wave = 0.55 + 0.45 * np.cos(2.0 * math.pi * (xx - shift)) * np.cos(
        2.0 * math.pi * (yy - 0.5 * shift)
    )
    jitter = 0.90 + 0.20 * rng_env.random((r, r))

    inflow_food = eco.food_inflow * climate.fertility_mult * fertility * wave * jitter
    inflow_a = eco.material_a_inflow * climate.mineral_mult * mask_a
    inflow_b = eco.material_b_inflow * climate.mineral_mult * mask_b

    for kind, arr, raw_inflow, decay_rate, cap in (
        ("food", field_state.food, inflow_food, eco.food_decay, eco.food_capacity),
        (
            "material_a",
            field_state.material_a,
            inflow_a,
            eco.material_a_decay,
            eco.material_a_capacity,
        ),
        (
            "material_b",
            field_state.material_b,
            inflow_b,
            eco.material_b_decay,
            eco.material_b_capacity,
        ),
    ):
        dec = arr * decay_rate
        arr -= dec
        field_state.ledger.decayed[kind] += float(dec.sum())

        headroom = np.maximum(0.0, cap - arr)
        added = np.minimum(np.maximum(0.0, raw_inflow), headroom)
        arr += added
        field_state.ledger.inflow[kind] += float(added.sum())

    if exp.dynamics.structures.allow_roads:
        if exp.dynamics.structures.road_decay > 0.0:
            field_state.road *= 1.0 - exp.dynamics.structures.road_decay
            field_state.road[field_state.road < 1e-4] = 0.0
    else:
        field_state.road.fill(0.0)


def ledger_residuals(
    field_state: CivEcologyField,
    agent_inv_a: float,
    agent_inv_b: float,
    struct_food: float,
    struct_a: float,
    struct_b: float,
    ruin_a: float,
    ruin_b: float,
) -> dict[str, float]:
    """Compute exact per-resource conservation residuals (0.0 = exact mass balance)."""
    held = {
        "food": float(field_state.food.sum()) + float(struct_food),
        "material_a": float(field_state.material_a.sum())
        + float(agent_inv_a)
        + float(struct_a)
        + float(ruin_a),
        "material_b": float(field_state.material_b.sum())
        + float(agent_inv_b)
        + float(struct_b)
        + float(ruin_b),
    }
    out: dict[str, float] = {}
    for k in RESOURCES:
        lhs = field_state.ledger.initial[k] + field_state.ledger.inflow[k]
        rhs = held[k] + field_state.ledger.consumed[k] + field_state.ledger.decayed[k]
        out[k] = abs(lhs - rhs)
    return out


def max_ledger_residual(
    field_state: CivEcologyField,
    agent_inv_a: float,
    agent_inv_b: float,
    struct_food: float,
    struct_a: float,
    struct_b: float,
    ruin_a: float,
    ruin_b: float,
) -> float:
    res = ledger_residuals(
        field_state, agent_inv_a, agent_inv_b, struct_food, struct_a, struct_b, ruin_a, ruin_b
    )
    return max(res.values()) if res else 0.0
