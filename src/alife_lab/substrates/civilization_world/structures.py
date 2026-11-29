"""Conserved-mass structures, post-collapse ancient ruins, and bounded World Chronicle."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alife_lab.core.spec import CivilizationWorldExperiment
from alife_lab.substrates.civilization_world.ecology import CivEcologyField
from alife_lab.substrates.cultural_world.memory import SkillRegistry, SkillSlot

STRUCTURE_KINDS = ("granary", "workshop", "library")
MAX_CHRONICLE = 256


@dataclass
class Structure:
    """Active built infrastructure holding conserved material/food mass and inscribed knowledge."""

    struct_id: int
    kind: str  # "granary" | "workshop" | "library"
    x: float
    y: float
    built_tick: int
    last_used_tick: int
    builder_id: int
    era_built: int
    mass_a: float
    mass_b: float
    food_store: float = 0.0
    inscribed_skills: list[int] = field(default_factory=list)
    uses: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "struct_id": int(self.struct_id),
            "kind": str(self.kind),
            "x": float(self.x),
            "y": float(self.y),
            "built_tick": int(self.built_tick),
            "last_used_tick": int(self.last_used_tick),
            "builder_id": int(self.builder_id),
            "era_built": int(self.era_built),
            "mass_a": float(self.mass_a),
            "mass_b": float(self.mass_b),
            "food_store": float(self.food_store),
            "inscribed_skills": [int(s) for s in self.inscribed_skills],
            "uses": int(self.uses),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Structure:
        return cls(
            struct_id=int(data["struct_id"]),
            kind=str(data["kind"]),
            x=float(data["x"]),
            y=float(data["y"]),
            built_tick=int(data["built_tick"]),
            last_used_tick=int(data["last_used_tick"]),
            builder_id=int(data["builder_id"]),
            era_built=int(data.get("era_built", 1)),
            mass_a=float(data["mass_a"]),
            mass_b=float(data["mass_b"]),
            food_store=float(data.get("food_store", 0.0)),
            inscribed_skills=[int(s) for s in data.get("inscribed_skills", [])],
            uses=int(data.get("uses", 0)),
        )


@dataclass
class Ruin:
    """Weathered collapsed structure preserving conserved material and sealed skill tablets."""

    ruin_id: int
    original_kind: str
    x: float
    y: float
    collapsed_tick: int
    age_ticks: int
    max_lifetime: int
    era_built: int
    mass_a: float
    mass_b: float
    inscribed_skills: list[int] = field(default_factory=list)
    excavations: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "ruin_id": int(self.ruin_id),
            "original_kind": str(self.original_kind),
            "x": float(self.x),
            "y": float(self.y),
            "collapsed_tick": int(self.collapsed_tick),
            "age_ticks": int(self.age_ticks),
            "max_lifetime": int(self.max_lifetime),
            "era_built": int(self.era_built),
            "mass_a": float(self.mass_a),
            "mass_b": float(self.mass_b),
            "inscribed_skills": [int(s) for s in self.inscribed_skills],
            "excavations": int(self.excavations),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Ruin:
        return cls(
            ruin_id=int(data["ruin_id"]),
            original_kind=str(data["original_kind"]),
            x=float(data["x"]),
            y=float(data["y"]),
            collapsed_tick=int(data["collapsed_tick"]),
            age_ticks=int(data["age_ticks"]),
            max_lifetime=int(data["max_lifetime"]),
            era_built=int(data.get("era_built", 1)),
            mass_a=float(data["mass_a"]),
            mass_b=float(data["mass_b"]),
            inscribed_skills=[int(s) for s in data.get("inscribed_skills", [])],
            excavations=int(data.get("excavations", 0)),
        )


@dataclass
class ChronicleEvent:
    """Macro-history event logged automatically for long-horizon civilization inspection."""

    event_id: int
    tick: int
    era: int
    # era_started | climate_shift | settlement_founded | tech_breakthrough
    # | ruin_formed | ruin_rediscovered | collapse
    kind: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "event_id": int(self.event_id),
            "tick": int(self.tick),
            "era": int(self.era),
            "kind": str(self.kind),
            "detail": dict(self.detail),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ChronicleEvent:
        return cls(
            event_id=int(data["event_id"]),
            tick=int(data["tick"]),
            era=int(data["era"]),
            kind=str(data["kind"]),
            detail=dict(data.get("detail") or {}),
        )


def append_chronicle(
    chronicle: list[ChronicleEvent],
    next_event_id: int,
    tick: int,
    era: int,
    kind: str,
    detail: dict[str, Any],
) -> int:
    """Append an event while keeping chronicle size strictly bounded for infinite runs."""
    chronicle.append(
        ChronicleEvent(event_id=next_event_id, tick=tick, era=era, kind=kind, detail=detail)
    )
    if len(chronicle) > MAX_CHRONICLE:
        # Preserve the earliest founding events + evenly thin mid-history + keep latest half intact.
        head = chronicle[:16]
        tail = chronicle[-(MAX_CHRONICLE // 2) :]
        middle = chronicle[16 : -(MAX_CHRONICLE // 2)]
        step = max(2, len(middle) // max(1, (MAX_CHRONICLE - len(head) - len(tail))))
        chronicle[:] = head + middle[::step] + tail
        if len(chronicle) > MAX_CHRONICLE:
            chronicle[:] = chronicle[-MAX_CHRONICLE:]
    return next_event_id + 1


def return_mass_to_soil(
    eco: CivEcologyField,
    exp: CivilizationWorldExperiment,
    x: float,
    y: float,
    mass_a: float,
    mass_b: float,
    food_mass: float = 0.0,
) -> None:
    """Return conserved mass to the local grid cell; overflow beyond capacity is logged as decay."""
    r = exp.world.resolution
    ix = math.floor(x / exp.world.width * r) % r
    iy = math.floor(y / exp.world.height * r) % r
    caps = (
        ("food", eco.food, food_mass, exp.dynamics.ecology.food_capacity),
        ("material_a", eco.material_a, mass_a, exp.dynamics.ecology.material_a_capacity),
        ("material_b", eco.material_b, mass_b, exp.dynamics.ecology.material_b_capacity),
    )
    for kind, arr, amt, cap in caps:
        if amt <= 0.0:
            continue
        room = max(0.0, float(cap - arr[iy, ix]))
        placed = min(amt, room)
        arr[iy, ix] += placed
        overflow = amt - placed
        if overflow > 0.0:
            eco.ledger.decayed[kind] += overflow


def periodic_dist2(x1: float, y1: float, x2: float, y2: float, w: float, h: float) -> float:
    dx = ((x1 - x2 + 0.5 * w) % w) - 0.5 * w
    dy = ((y1 - y2 + 0.5 * h) % h) - 0.5 * h
    return dx * dx + dy * dy


def structure_mass_totals(structures: list[Structure]) -> tuple[float, float, float]:
    food = sum(st.food_store for st in structures)
    ma = sum(st.mass_a for st in structures)
    mb = sum(st.mass_b for st in structures)
    return float(food), float(ma), float(mb)


def ruin_mass_totals(ruins: list[Ruin]) -> tuple[float, float]:
    ma = sum(ru.mass_a for ru in ruins)
    mb = sum(ru.mass_b for ru in ruins)
    return float(ma), float(mb)


def learn_skill_into_slots(
    slots: list[SkillSlot],
    skill_id: int,
    teacher_id: int,
    mode: str,
    tick: int,
    max_slots: int,
    registry: SkillRegistry,
) -> bool:
    """Insert ``skill_id`` into an agent's cultural slots if novel (replacing weakest if full)."""
    if skill_id not in registry.procedures:
        return False
    if any(sl.skill_id == skill_id for sl in slots):
        return False
    new_slot = SkillSlot(
        skill_id=skill_id,
        teacher_id=teacher_id,
        mode=mode,
        acquired_tick=tick,
        uses=0,
    )
    if len(slots) < max_slots:
        slots.append(new_slot)
        return True
    # Replace lowest-efficiency existing skill only if the incoming skill is strictly better.
    incoming_eff = registry.procedures[skill_id].efficiency
    worst_idx = min(
        range(len(slots)),
        key=lambda i: (
            registry.procedures[slots[i].skill_id].efficiency
            if slots[i].skill_id in registry.procedures
            else -1.0
        ),
    )
    worst_eff = (
        registry.procedures[slots[worst_idx].skill_id].efficiency
        if slots[worst_idx].skill_id in registry.procedures
        else -1.0
    )
    if incoming_eff > worst_eff + 1e-6:
        slots[worst_idx] = new_slot
        return True
    return False


def update_structures_and_ruins(
    structures: list[Structure],
    ruins: list[Ruin],
    eco: CivEcologyField,
    exp: CivilizationWorldExperiment,
    tick: int,
    era: int,
    next_ruin_id: int,
    chronicle: list[ChronicleEvent],
    next_event_id: int,
) -> tuple[int, int]:
    """Collapse neglected structures into ancient ruins and weather expired ruins back to soil."""
    scfg = exp.dynamics.structures
    surviving_structs: list[Structure] = []
    for st in structures:
        idle = tick - st.last_used_tick
        if idle >= scfg.structure_idle_ticks:
            # Stored food spoils on collapse; material mass either forms a Ruin or returns to soil.
            if st.food_store > 0.0:
                eco.ledger.decayed["food"] += st.food_store
            if scfg.allow_ruins and len(ruins) < scfg.max_ruins:
                ruins.append(
                    Ruin(
                        ruin_id=next_ruin_id,
                        original_kind=st.kind,
                        x=st.x,
                        y=st.y,
                        collapsed_tick=tick,
                        age_ticks=0,
                        max_lifetime=scfg.ruin_lifetime,
                        era_built=st.era_built,
                        mass_a=st.mass_a,
                        mass_b=st.mass_b,
                        inscribed_skills=list(st.inscribed_skills),
                        excavations=0,
                    )
                )
                if st.inscribed_skills or st.kind == "library":
                    next_event_id = append_chronicle(
                        chronicle,
                        next_event_id,
                        tick,
                        era,
                        "ruin_formed",
                        {
                            "ruin_id": next_ruin_id,
                            "original_kind": st.kind,
                            "skills": len(st.inscribed_skills),
                            "x": round(st.x, 1),
                            "y": round(st.y, 1),
                        },
                    )
                next_ruin_id += 1
            else:
                return_mass_to_soil(eco, exp, st.x, st.y, st.mass_a, st.mass_b)
        else:
            surviving_structs.append(st)
    structures[:] = surviving_structs

    surviving_ruins: list[Ruin] = []
    for ru in ruins:
        ru.age_ticks += 1
        if ru.age_ticks >= ru.max_lifetime:
            return_mass_to_soil(eco, exp, ru.x, ru.y, ru.mass_a, ru.mass_b)
        else:
            surviving_ruins.append(ru)
    ruins[:] = surviving_ruins
    return next_ruin_id, next_event_id


def nearest_structure_features(
    xs: np.ndarray[Any, np.dtype[np.float64]],
    ys: np.ndarray[Any, np.dtype[np.float64]],
    structures: list[Structure],
    ruins: list[Ruin],
    w: float,
    h: float,
    sense_range: float = 8.0,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    """Vectorized proximity signals in [0, 1] for nearby structures and ancient ruins."""
    n = xs.size
    near_struct = np.zeros(n, dtype=np.float64)
    near_ruin = np.zeros(n, dtype=np.float64)
    if n == 0:
        return near_struct, near_ruin
    r2 = sense_range * sense_range
    if structures:
        sx = np.asarray([s.x for s in structures], dtype=np.float64)
        sy = np.asarray([s.y for s in structures], dtype=np.float64)
        dx = ((xs[:, None] - sx[None, :] + 0.5 * w) % w) - 0.5 * w
        dy = ((ys[:, None] - sy[None, :] + 0.5 * h) % h) - 0.5 * h
        min_d2 = np.min(dx * dx + dy * dy, axis=1)
        near_struct = np.clip(1.0 - np.sqrt(np.minimum(min_d2, r2)) / sense_range, 0.0, 1.0)
    if ruins:
        rx = np.asarray([u.x for u in ruins], dtype=np.float64)
        ry = np.asarray([u.y for u in ruins], dtype=np.float64)
        dx = ((xs[:, None] - rx[None, :] + 0.5 * w) % w) - 0.5 * w
        dy = ((ys[:, None] - ry[None, :] + 0.5 * h) % h) - 0.5 * h
        min_d2 = np.min(dx * dx + dy * dy, axis=1)
        near_ruin = np.clip(1.0 - np.sqrt(np.minimum(min_d2, r2)) / sense_range, 0.0, 1.0)
    return near_struct, near_ruin
