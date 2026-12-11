"""Structured binary ``civ_v1`` frame codec and exact deterministic checkpoint codec."""

from __future__ import annotations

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
CIV_V1_GRID_LAYERS = 5
CIV_V1_AGENT_STRIDE = 9


def render_frame(state: CivilizationWorldState) -> tuple[dict[str, Any], bytes]:
    """Encode ``civilization_world`` state into the compact GPU-ready ``civ_v1`` binary frame.

    Binary layout (4-byte aligned, little-endian):
      1. ``5 * r * r`` ``uint8`` bytes: flattened ``(r, r)`` planes for
         ``[elevation, food, material_a, material_b, road]`` normalized to ``[0..255]``.
      2. ``(4 - (5 * r * r) % 4) % 4`` zero padding bytes.
      3. ``num_agents * 9 * 4`` ``<f4`` bytes (shape ``(num_agents, 9)``):
         ``[x, y, heading, energy_norm, role_code, polity_r, polity_g, polity_b, carry_norm]``.
    """
    r = int(state.eco.food.shape[0])
    a = state.agents
    n = int(a.n)

    g_elev = np.rint(np.clip(state.eco.elevation, 0.0, 1.0) * 255.0).astype(np.uint8)
    g_food = np.rint(np.clip(state.eco.food / max(1e-6, state.food_cap), 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    g_mata = np.rint(
        np.clip(state.eco.material_a / max(1e-6, state.mat_a_cap), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    g_matb = np.rint(
        np.clip(state.eco.material_b / max(1e-6, state.mat_b_cap), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    g_road = np.rint(np.clip(state.eco.road, 0.0, 1.0) * 255.0).astype(np.uint8)

    grid_bytes = np.stack((g_elev, g_food, g_mata, g_matb, g_road), axis=0).tobytes()
    pad_len = (4 - (len(grid_bytes) % 4)) % 4
    pad_bytes = b"\x00" * pad_len

    polity_rgb: dict[int, tuple[float, float, float]] = (
        {p.polity_id: hex_to_rgb(p.emblem_hex) for p in state.polities} if state.polities else {}
    )

    agents_buf = np.empty((n, CIV_V1_AGENT_STRIDE), dtype="<f4")
    if n > 0:
        agents_buf[:, 0] = a.x
        agents_buf[:, 1] = a.y
        agents_buf[:, 2] = a.heading
        agents_buf[:, 3] = np.clip(a.energy / 12.0, 0.0, 1.5)
        roles = np.zeros(n, dtype="<f4")
        pr = np.full(n, -1.0, dtype="<f4")
        pg = np.full(n, -1.0, dtype="<f4")
        pb = np.full(n, -1.0, dtype="<f4")
        for k in range(n):
            slots = a.skills[k]
            if slots:
                if any(sl.mode == "excavate" for sl in slots):
                    roles[k] = 3.0
                elif any(sl.teacher_id >= 0 for sl in slots):
                    roles[k] = 2.0
                else:
                    roles[k] = 1.0
            if polity_rgb:
                rgb = polity_rgb.get(int(a.polity_id[k]))
                if rgb is not None:
                    pr[k] = rgb[0]
                    pg[k] = rgb[1]
                    pb[k] = rgb[2]
        agents_buf[:, 4] = roles
        agents_buf[:, 5] = pr
        agents_buf[:, 6] = pg
        agents_buf[:, 7] = pb
        agents_buf[:, 8] = np.clip((a.inv_a + a.inv_b) / 2.0, 0.0, 1.0)

    data = grid_bytes + pad_bytes + agents_buf.tobytes()

    header: dict[str, Any] = {
        "codec": "civ_v1",
        "width": r,
        "height": r,
        "world_width": float(state.world_width),
        "world_height": float(state.world_height),
        "tick": int(state.tick),
        "era": int(state.era),
        "climate": str(state.current_climate),
        "population": n,
        "road_coverage": float(np.mean(state.eco.road > 0.12)),
        "grid_layers": CIV_V1_GRID_LAYERS,
        "num_agents": n,
        "agent_stride": CIV_V1_AGENT_STRIDE,
        "structures": [
            {
                "id": int(st.struct_id),
                "kind": str(st.kind),
                "x": round(float(st.x), 2),
                "y": round(float(st.y), 2),
                "era": int(st.era_built),
                "uses": int(st.uses),
                "skills": len(st.inscribed_skills),
                "food": round(float(st.food_store), 2),
            }
            for st in state.structures[:64]
        ],
        "ruins": [
            {
                "id": int(ru.ruin_id),
                "kind": str(ru.original_kind),
                "x": round(float(ru.x), 2),
                "y": round(float(ru.y), 2),
                "era": int(ru.era_built),
                "skills": len(ru.inscribed_skills),
                "excavations": int(ru.excavations),
                "age_frac": round(float(ru.age_ticks / max(1, ru.max_lifetime)), 3),
            }
            for ru in state.ruins[:64]
        ],
        "polities": [
            {
                "id": int(p.polity_id),
                "members": int(p.member_count),
                "cx": round(float(p.centroid_x), 2),
                "cy": round(float(p.centroid_y), 2),
                "hex": str(p.emblem_hex),
            }
            for p in state.polities[:12]
        ],
        "fx": [dict(ev) for ev in state.last_fx[:48]],
        "recent_chronicle": [ev.to_json() for ev in state.chronicle[-4:]],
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
            "last_fx": [dict(ev) for ev in state.last_fx[:48]],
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
        last_fx=[dict(ev) for ev in meta.get("last_fx", [])],
    )
