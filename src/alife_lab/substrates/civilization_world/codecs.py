"""2D topographic/road/architecture renderer and exact deterministic checkpoint codec."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from alife_lab.core.spec import CivilizationWorldExperiment
from alife_lab.substrates.civilization_world.agents import CivAgents
from alife_lab.substrates.civilization_world.ecology import (
    CivEcologyField,
    CivResourceLedger,
)
from alife_lab.substrates.civilization_world.model import RNG_NAMES, CivilizationWorldState
from alife_lab.substrates.civilization_world.polities import Polity, hex_to_rgb
from alife_lab.substrates.civilization_world.structures import ChronicleEvent, Ruin, Structure
from alife_lab.substrates.cultural_world.memory import SkillRegistry, SkillSlot

SERIALIZE_VERSION = 1
RENDER_SCALE = 8


def render_frame(state: CivilizationWorldState) -> tuple[dict[str, Any], bytes]:
    """Render terrain elevation, climate tint, glowing roads, structures, ruins, and citizens."""
    s = RENDER_SCALE
    r = int(state.eco.food.shape[0])
    w, h = float(state.world_width), float(state.world_height)
    epoch = state.current_climate

    size = r * s
    elev = state.eco.elevation
    food_n = np.clip(state.eco.food / max(1e-6, state.food_cap), 0.0, 1.0)
    mata_n = np.clip(state.eco.material_a / max(1e-6, state.mat_a_cap), 0.0, 1.0)
    matb_n = np.clip(state.eco.material_b / max(1e-6, state.mat_b_cap), 0.0, 1.0)
    road_n = np.clip(state.eco.road, 0.0, 1.0)

    # Base topographic + biome palette
    cr = 0.08 + 0.20 * elev + 0.28 * mata_n
    cg = 0.11 + 0.12 * (1.0 - elev) + 0.44 * food_n
    cb = 0.10 + 0.14 * elev + 0.38 * matb_n

    # Subtle climate atmosphere tint
    if epoch == "ice_age":
        cr = cr * 0.78 + 0.06
        cg = cg * 0.88 + 0.08
        cb = np.clip(cb * 1.15 + 0.16, 0.0, 1.0)
    elif epoch == "drought":
        cr = np.clip(cr * 1.18 + 0.10, 0.0, 1.0)
        cg = cg * 0.82 + 0.04
        cb = cb * 0.72
    elif epoch == "mineral_surge":
        cr = np.clip(cr + 0.07 * elev, 0.0, 1.0)
        cb = np.clip(cb + 0.09 * elev, 0.0, 1.0)

    # Golden-ochre emergent road network etched onto the terrain
    road_glow = np.power(road_n, 0.7) * 0.65
    cr = np.clip(cr * (1.0 - road_glow) + 0.94 * road_glow, 0.0, 1.0)
    cg = np.clip(cg * (1.0 - road_glow) + 0.78 * road_glow, 0.0, 1.0)
    cb = np.clip(cb * (1.0 - road_glow) + 0.36 * road_glow, 0.0, 1.0)

    img = np.zeros((size, size, 3), dtype=np.float32)
    ones = np.ones((s, s), dtype=np.float32)
    img[..., 0] = np.kron(cr.astype(np.float32), ones)
    img[..., 1] = np.kron(cg.astype(np.float32), ones)
    img[..., 2] = np.kron(cb.astype(np.float32), ones)

    a = state.agents
    polity_rgb: dict[int, tuple[float, float, float]] = (
        {p.polity_id: hex_to_rgb(p.emblem_hex) for p in state.polities} if state.polities else {}
    )
    if polity_rgb and a.n > 0:
        # Subtle territorial emblem glow underneath ruins/structures/citizens
        apx_p = np.floor(a.x / w * size).astype(np.int64) % size
        apy_p = np.floor(a.y / h * size).astype(np.int64) % size
        alpha_aura = np.float32(0.20)
        for k in range(a.n):
            pid = int(a.polity_id[k])
            rgb = polity_rgb.get(pid)
            if rgb is None:
                continue
            y0, y1 = max(0, int(apy_p[k]) - 3), min(size, int(apy_p[k]) + 4)
            x0, x1 = max(0, int(apx_p[k]) - 3), min(size, int(apx_p[k]) + 4)
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - alpha_aura) + (
                np.asarray(rgb, dtype=np.float32) * alpha_aura
            )

    # Draw Ancient Ruins (hollow lavender-stone 5x5 frames so buried history stands out)
    for ru in state.ruins:
        px = math.floor(ru.x / w * size) % size
        py = math.floor(ru.y / h * size) % size
        y0, y1 = max(0, py - 2), min(size, py + 3)
        x0, x1 = max(0, px - 2), min(size, px + 3)
        col = (0.76, 0.62, 0.96) if ru.inscribed_skills else (0.58, 0.56, 0.64)
        img[y0:y1, x0:x1] = col
        if y1 - y0 >= 3 and x1 - x0 >= 3:
            img[y0 + 1 : y1 - 1, x0 + 1 : x1 - 1] = (0.14, 0.12, 0.22)

    # Draw Active Structures (5x5 architectural blocks)
    for st in state.structures:
        px = math.floor(st.x / w * size) % size
        py = math.floor(st.y / h * size) % size
        y0, y1 = max(0, py - 2), min(size, py + 3)
        x0, x1 = max(0, px - 2), min(size, px + 3)
        if st.kind == "library":
            col = (0.18, 0.96, 0.98)  # luminous cyan library/monument
        elif st.kind == "granary":
            col = (0.98, 0.86, 0.22)  # warm harvest gold granary
        else:
            col = (0.98, 0.52, 0.18)  # forge orange workshop
        img[y0:y1, x0:x1] = col

    # Draw Citizens (3x3 dots color-coded by cultural provenance + optional 5x5 polity emblem rim)
    if a.n > 0:
        apx = np.floor(a.x / w * size).astype(np.int64) % size
        apy = np.floor(a.y / h * size).astype(np.int64) % size
        for k in range(a.n):
            if polity_rgb:
                pid = int(a.polity_id[k])
                rgb = polity_rgb.get(pid)
                if rgb is not None:
                    ry0, ry1 = max(0, int(apy[k]) - 2), min(size, int(apy[k]) + 3)
                    rx0, rx1 = max(0, int(apx[k]) - 2), min(size, int(apx[k]) + 3)
                    img[ry0:ry1, rx0:rx1] = img[ry0:ry1, rx0:rx1] * 0.40 + (
                        np.asarray(rgb, dtype=np.float32) * 0.60
                    )
            slots = a.skills[k]
            if not slots:
                col = (0.82, 0.85, 0.89)  # pale silver: naive citizen
            elif any(sl.mode == "excavate" for sl in slots):
                col = (0.20, 0.98, 0.55)  # bright emerald: ancient ruin scholar!
            elif any(sl.teacher_id >= 0 for sl in slots):
                col = (0.96, 0.36, 0.88)  # magenta: social/library learner
            else:
                col = (1.00, 0.74, 0.16)  # amber: inventor
            y0, y1 = max(0, int(apy[k]) - 1), min(size, int(apy[k]) + 2)
            x0, x1 = max(0, int(apx[k]) - 1), min(size, int(apx[k]) + 2)
            img[y0:y1, x0:x1] = col

    data = np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8).tobytes()
    header: dict[str, Any] = {
        "codec": "field_u8",
        "width": size,
        "height": size,
        "channels": 3,
        "scale": (
            "terrain + golden roads; structures: cyan=library, gold=granary, orange=workshop; "
            "violet frame=ancient ruin; citizens: silver=naive, amber=inventor, "
            "magenta=learner, emerald=ruin scholar"
        ),
    }
    return header, data


def serialize_state(state: CivilizationWorldState) -> dict[str, Any]:
    arrays = {k: v.copy() for k, v in state.agents.array_fields().items()}
    arrays.update(
        {
            "elevation": state.eco.elevation.copy(),
            "road": state.eco.road.copy(),
            "food": state.eco.food.copy(),
            "material_a": state.eco.material_a.copy(),
            "material_b": state.eco.material_b.copy(),
        }
    )
    return {
        "arrays": arrays,
        "meta": {
            "serialize_version": SERIALIZE_VERSION,
            "tick": int(state.tick),
            "era": int(state.era),
            "next_id": int(state.next_id),
            "next_skill_id": int(state.next_skill_id),
            "next_struct_id": int(state.next_struct_id),
            "next_ruin_id": int(state.next_ruin_id),
            "next_event_id": int(state.next_event_id),
            "current_climate": str(state.current_climate),
            "climate_phase_offset": float(state.climate_phase_offset),
            "climate_override": state.climate_override,
            "extinct_ticks": int(state.extinct_ticks),
            "best_depth_seen": int(state.best_depth_seen),
            "peak_population_era": int(state.peak_population_era),
            "collapse_logged_era": int(state.collapse_logged_era),
            "settlement_logged_era": int(state.settlement_logged_era),
            "births": int(state.births),
            "deaths": int(state.deaths),
            "skill_uses_total": int(state.skill_uses_total),
            "skill_uses_post_death": int(state.skill_uses_post_death),
            "net_utility_sum": float(state.net_utility_sum),
            "ruin_excavations": int(state.ruin_excavations),
            "ruin_rediscoveries": int(state.ruin_rediscoveries),
            "trade_count": int(state.trade_count),
            "trade_volume": float(state.trade_volume),
            "exchange_override": state.exchange_override,
            "wiring_override": state.wiring_override,
            "norms_override": state.norms_override,
            "next_polity_id": int(state.next_polity_id),
            "altruistic_transfers": int(state.altruistic_transfers),
            "sanction_events": int(state.sanction_events),
            "polities": [p.to_json() for p in state.polities],
            "world_width": float(state.world_width),
            "world_height": float(state.world_height),
            "food_cap": float(state.food_cap),
            "mat_a_cap": float(state.mat_a_cap),
            "mat_b_cap": float(state.mat_b_cap),
            "agent_role_uses": {str(k): list(v) for k, v in state.agent_role_uses.items()},
            "ledger": state.eco.ledger.to_json(),
            "agent_skills": [[sl.to_json() for sl in slots] for slots in state.agents.skills],
            "registry": state.registry.to_json(),
            "structures": [st.to_json() for st in state.structures],
            "ruins": [ru.to_json() for ru in state.ruins],
            "chronicle": [ev.to_json() for ev in state.chronicle],
            "rngs": {name: state.rngs[name].bit_generator.state for name in RNG_NAMES},
        },
    }


def deserialize_state(
    payload: dict[str, Any], exp: CivilizationWorldExperiment
) -> CivilizationWorldState:
    arrs = payload["arrays"]
    meta = payload["meta"]
    skills = [[SkillSlot.from_json(d) for d in slots] for slots in meta["agent_skills"]]
    n_ag = int(arrs["ids"].shape[0])
    agents = CivAgents(
        ids=arrs["ids"].copy(),
        parent=arrs["parent"].copy(),
        birth=arrs["birth"].copy(),
        age=arrs["age"].copy(),
        x=arrs["x"].copy(),
        y=arrs["y"].copy(),
        heading=arrs["heading"].copy(),
        w1=arrs["w1"].copy(),
        b1=arrs["b1"].copy(),
        w2=arrs["w2"].copy(),
        b2=arrs["b2"].copy(),
        gene_lr=arrs["gene_lr"].copy(),
        gene_social=arrs["gene_social"].copy(),
        energy=arrs["energy"].copy(),
        inv_a=arrs["inv_a"].copy(),
        inv_b=arrs["inv_b"].copy(),
        dw2=arrs["dw2"].copy(),
        rbase=arrs["rbase"].copy(),
        brain_v=(
            arrs["brain_v"].copy()
            if "brain_v" in arrs
            else np.zeros((n_ag, arrs["b1"].shape[1]), dtype=np.float64)
        ),
        symbol_vec=(
            arrs["symbol_vec"].copy()
            if "symbol_vec" in arrs
            else np.full((n_ag, 4), 0.5, dtype=np.float64)
        ),
        norms=(
            arrs["norms"].copy() if "norms" in arrs else np.full((n_ag, 4), 0.5, dtype=np.float64)
        ),
        polity_id=(
            arrs["polity_id"].copy() if "polity_id" in arrs else np.full(n_ag, -1, dtype=np.int64)
        ),
        skills=skills,
    )
    eco = CivEcologyField(
        elevation=arrs["elevation"].copy(),
        road=arrs["road"].copy(),
        food=arrs["food"].copy(),
        material_a=arrs["material_a"].copy(),
        material_b=arrs["material_b"].copy(),
        ledger=CivResourceLedger.from_json(meta["ledger"]),
    )
    rngs: dict[str, np.random.Generator] = {}
    for name in RNG_NAMES:
        bg = np.random.PCG64()
        bg.state = meta["rngs"][name]
        rngs[name] = np.random.Generator(bg)

    role_uses = {
        int(k): (int(v[0]), int(v[1]), int(v[2]))
        for k, v in (meta.get("agent_role_uses") or {}).items()
    }
    return CivilizationWorldState(
        eco=eco,
        agents=agents,
        registry=SkillRegistry.from_json(meta["registry"]),
        tick=int(meta["tick"]),
        era=int(meta["era"]),
        next_id=int(meta["next_id"]),
        next_skill_id=int(meta["next_skill_id"]),
        next_struct_id=int(meta["next_struct_id"]),
        next_ruin_id=int(meta["next_ruin_id"]),
        next_event_id=int(meta["next_event_id"]),
        rngs=rngs,
        structures=[Structure.from_json(d) for d in meta.get("structures", [])],
        ruins=[Ruin.from_json(d) for d in meta.get("ruins", [])],
        chronicle=[ChronicleEvent.from_json(d) for d in meta.get("chronicle", [])],
        current_climate=str(meta.get("current_climate", "temperate")),
        climate_phase_offset=float(meta.get("climate_phase_offset", 0.0)),
        climate_override=meta.get("climate_override"),
        extinct_ticks=int(meta.get("extinct_ticks", 0)),
        best_depth_seen=int(meta.get("best_depth_seen", 0)),
        peak_population_era=int(meta.get("peak_population_era", 0)),
        collapse_logged_era=int(meta.get("collapse_logged_era", 0)),
        settlement_logged_era=int(meta.get("settlement_logged_era", 0)),
        births=int(meta.get("births", 0)),
        deaths=int(meta.get("deaths", 0)),
        skill_uses_total=int(meta.get("skill_uses_total", 0)),
        skill_uses_post_death=int(meta.get("skill_uses_post_death", 0)),
        net_utility_sum=float(meta.get("net_utility_sum", 0.0)),
        ruin_excavations=int(meta.get("ruin_excavations", 0)),
        ruin_rediscoveries=int(meta.get("ruin_rediscoveries", 0)),
        trade_count=int(meta.get("trade_count", 0)),
        trade_volume=float(meta.get("trade_volume", 0.0)),
        exchange_override=meta.get("exchange_override"),
        wiring_override=meta.get("wiring_override"),
        norms_override=meta.get("norms_override"),
        polities=[Polity.from_json(d) for d in meta.get("polities", [])],
        next_polity_id=int(meta.get("next_polity_id", 1)),
        altruistic_transfers=int(meta.get("altruistic_transfers", 0)),
        sanction_events=int(meta.get("sanction_events", 0)),
        agent_role_uses=role_uses,
        world_width=float(meta.get("world_width", exp.world.width)),
        world_height=float(meta.get("world_height", exp.world.height)),
        food_cap=float(meta.get("food_cap", exp.dynamics.ecology.food_capacity)),
        mat_a_cap=float(meta.get("mat_a_cap", exp.dynamics.ecology.material_a_capacity)),
        mat_b_cap=float(meta.get("mat_b_cap", exp.dynamics.ecology.material_b_capacity)),
    )
