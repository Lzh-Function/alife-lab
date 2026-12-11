"""Authoritative state transition for ``civilization_world`` (ADR 0057)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alife_lab.core.spec import CivilizationWorldExperiment
from alife_lab.substrates.civilization_world.agents import (
    CivAgents,
    apply_lifetime_learning,
    choose_actions,
    compute_sensors,
    grid_cells,
    init_agents,
    make_offspring,
)
from alife_lab.substrates.civilization_world.brain import (
    ConnectomeMotif,
    build_connectome_motif,
    compute_brain_telemetry,
)
from alife_lab.substrates.civilization_world.ecology import (
    CivEcologyField,
    ClimateSnapshot,
    compute_climate,
    init_ecology,
    max_ledger_residual,
    step_ecology,
)
from alife_lab.substrates.civilization_world.polities import (
    POLITY_CLUSTER_INTERVAL,
    Polity,
    cluster_polities,
    compute_social_metrics,
    partner_acceptance,
    step_social_dynamics,
)
from alife_lab.substrates.civilization_world.structures import (
    ChronicleEvent,
    Ruin,
    Structure,
    append_chronicle,
    learn_skill_into_slots,
    periodic_dist2,
    return_mass_to_soil,
    ruin_mass_totals,
    structure_mass_totals,
    update_structures_and_ruins,
)
from alife_lab.substrates.cultural_world.memory import (
    SkillProcedure,
    SkillRegistry,
    SkillSlot,
    evaluate_skill_utility,
    improve_skill,
    invent_skill,
)
from alife_lab.substrates.cultural_world.technology import compose_skills

RNG_NAMES = ("env", "birth", "policy", "learn", "transmit", "tech")


@dataclass
class CivilizationWorldState:
    eco: CivEcologyField
    agents: CivAgents
    registry: SkillRegistry
    tick: int
    era: int
    next_id: int
    next_skill_id: int
    next_struct_id: int
    next_ruin_id: int
    next_event_id: int
    rngs: dict[str, np.random.Generator] = field(repr=False)
    structures: list[Structure] = field(default_factory=list)
    ruins: list[Ruin] = field(default_factory=list)
    chronicle: list[ChronicleEvent] = field(default_factory=list)
    # Climate & era tracking
    current_climate: str = "temperate"
    climate_phase_offset: float = 0.0
    climate_override: str | None = None
    extinct_ticks: int = 0
    best_depth_seen: int = 0
    peak_population_era: int = 0
    collapse_logged_era: int = 0
    settlement_logged_era: int = 0
    # Cumulative statistics
    births: int = 0
    deaths: int = 0
    skill_uses_total: int = 0
    skill_uses_post_death: int = 0
    net_utility_sum: float = 0.0
    ruin_excavations: int = 0
    ruin_rediscoveries: int = 0
    trade_count: int = 0
    trade_volume: float = 0.0
    exchange_override: bool | None = None
    wiring_override: bool | None = None
    norms_override: bool | None = None
    polities: list[Polity] = field(default_factory=list)
    next_polity_id: int = 1
    altruistic_transfers: int = 0
    sanction_events: int = 0
    agent_role_uses: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    # Cached geometry & display capacities so render(state) requires no spec
    world_width: float = 40.0
    world_height: float = 40.0
    food_cap: float = 4.0
    mat_a_cap: float = 3.2
    mat_b_cap: float = 3.2
    # Display-only visual FX events emitted during the most recent tick (capped at 48, never
    # read by dynamics or RNG so simulation determinism is unaffected).
    last_fx: list[dict[str, Any]] = field(default_factory=list, repr=False)


def _append_fx(state: CivilizationWorldState, item: dict[str, Any]) -> None:
    if len(state.last_fx) < 48:
        state.last_fx.append(item)


def norms_enabled(state: CivilizationWorldState, exp: CivilizationWorldExperiment) -> bool:
    """Resolve whether social norms are active, honoring ``norms_override``."""
    sc = exp.dynamics.effective_social()
    if state.norms_override is not None:
        return bool(state.norms_override)
    return bool(sc.allow_norms)


def active_motif(
    state: CivilizationWorldState, exp: CivilizationWorldExperiment
) -> ConnectomeMotif | None:
    """Resolve the active connectome motif (or None for MLP), honoring wiring_override."""
    ctrl = exp.dynamics.controller
    if ctrl.kind == "mlp":
        return None
    is_shuffled = (
        ctrl.kind == "connectome_shuffled"
        if state.wiring_override is None
        else bool(state.wiring_override)
    )
    return build_connectome_motif(
        ctrl.effective_connectome_source(),
        shuffled=is_shuffled,
        seed=int(exp.seed),
    )


def init_world(exp: CivilizationWorldExperiment) -> CivilizationWorldState:
    ss = np.random.SeedSequence(int(exp.seed))
    children = ss.spawn(len(RNG_NAMES))
    rngs = {
        name: np.random.Generator(np.random.PCG64(child))
        for name, child in zip(RNG_NAMES, children, strict=True)
    }
    eco = init_ecology(exp, rngs["env"])
    agents = init_agents(exp, rngs["birth"], start_id=0, birth_tick=0)
    climate = compute_climate(0, exp, 0.0, None)
    chronicle: list[ChronicleEvent] = []
    next_ev = append_chronicle(
        chronicle,
        1,
        0,
        1,
        "era_started",
        {"population": agents.n, "climate": climate.epoch},
    )
    state = CivilizationWorldState(
        eco=eco,
        agents=agents,
        registry=SkillRegistry(),
        tick=0,
        era=1,
        next_id=agents.n,
        next_skill_id=1,
        next_struct_id=1,
        next_ruin_id=1,
        next_event_id=next_ev,
        rngs=rngs,
        chronicle=chronicle,
        current_climate=climate.epoch,
        peak_population_era=agents.n,
        world_width=float(exp.world.width),
        world_height=float(exp.world.height),
        food_cap=float(exp.dynamics.ecology.food_capacity),
        mat_a_cap=float(exp.dynamics.ecology.material_a_capacity),
        mat_b_cap=float(exp.dynamics.ecology.material_b_capacity),
    )
    if exp.dynamics.effective_social().allow_polities:
        state.polities, state.next_polity_id, state.next_event_id = cluster_polities(
            state.agents.x,
            state.agents.y,
            state.agents.symbol_vec,
            state.agents.norms,
            state.agents.polity_id,
            state.polities,
            state.next_polity_id,
            exp,
            0,
            state.era,
            state.chronicle,
            state.next_event_id,
            log_events=True,
        )
    return state


def _available_for_skill(proc: SkillProcedure, inv_a: float, inv_b: float) -> float:
    if proc.target_resource == 3:
        return 2.0 * min(inv_a, inv_b) if (inv_a >= 0.18 and inv_b >= 0.18) else 0.0
    if proc.target_resource == 1:
        return inv_a if inv_a >= 0.30 else 0.0
    return inv_b if inv_b >= 0.30 else 0.0


def _pick_composition_pair(
    slots: list[SkillSlot], registry: SkillRegistry
) -> tuple[SkillProcedure, SkillProcedure] | None:
    procs = [registry.procedures[sl.skill_id] for sl in slots if sl.skill_id in registry.procedures]
    uniq = {p.skill_id: p for p in procs}
    distinct = list(uniq.values())
    if len(distinct) < 2:
        return None
    ones = [p for p in distinct if p.target_resource == 1]
    twos = [p for p in distinct if p.target_resource == 2]
    if ones and twos:
        return max(ones, key=lambda p: p.efficiency), max(twos, key=lambda p: p.efficiency)
    distinct.sort(key=lambda p: p.efficiency, reverse=True)
    return distinct[0], distinct[1]


def _specialization_mult(counts: tuple[int, int, int], target_resource: int, bonus: float) -> float:
    tot = counts[0] + counts[1] + counts[2]
    if tot < 2 or bonus <= 0.0:
        return 1.0
    idx = 0 if target_resource == 1 else (1 if target_resource == 2 else 2)
    share = counts[idx] / tot
    return 1.0 + bonus * max(0.0, share - 0.34)


def _active_skill_set(state: CivilizationWorldState) -> set[int]:
    """Return skill IDs held by living citizens."""
    out: set[int] = set()
    for slots in state.agents.skills:
        for sl in slots:
            out.add(sl.skill_id)
    return out


def compact_memory(state: CivilizationWorldState) -> None:
    """Keep SkillRegistry and auxiliary dicts strictly O(1) bounded over infinite ticks."""
    keep_skills = _active_skill_set(state)
    for st in state.structures:
        keep_skills.update(st.inscribed_skills)
    for ru in state.ruins:
        keep_skills.update(ru.inscribed_skills)

    # Retain up to 8 ancestor hops for lineage continuity without unbounded growth.
    frontier = set(keep_skills)
    for _ in range(8):
        nxt: set[int] = set()
        for sid in frontier:
            proc = state.registry.procedures.get(sid)
            if proc is None:
                continue
            if proc.parent_skill_id >= 0 and proc.parent_skill_id not in keep_skills:
                nxt.add(proc.parent_skill_id)
            if proc.secondary_parent_id >= 0 and proc.secondary_parent_id not in keep_skills:
                nxt.add(proc.secondary_parent_id)
        if not nxt:
            break
        keep_skills.update(nxt)
        frontier = nxt

    state.registry.procedures = {
        sid: proc for sid, proc in state.registry.procedures.items() if sid in keep_skills
    }
    referenced_inventors = {proc.inventor_id for proc in state.registry.procedures.values()}
    state.registry.inventor_death_tick = {
        aid: dt
        for aid, dt in state.registry.inventor_death_tick.items()
        if aid in referenced_inventors
    }

    living_ids = set(int(x) for x in state.agents.ids.tolist())
    state.agent_role_uses = {
        aid: cnt for aid, cnt in state.agent_role_uses.items() if aid in living_ids
    }


def _apply_local_barter(state: CivilizationWorldState, exp: CivilizationWorldExperiment) -> None:
    allow_ex = (
        exp.dynamics.culture.allow_exchange
        if state.exchange_override is None
        else bool(state.exchange_override)
    )
    if not allow_ex or state.agents.n < 2:
        return
    a = state.agents
    lot = exp.dynamics.culture.exchange_lot
    rng_r2 = exp.dynamics.culture.exchange_range**2
    w, h = exp.world.width, exp.world.height
    # Surplus A wants B; surplus B wants A.
    want_b = [i for i in range(a.n) if a.inv_a[i] >= lot and a.inv_a[i] > a.inv_b[i] + 0.15]
    want_a = [i for i in range(a.n) if a.inv_b[i] >= lot and a.inv_b[i] > a.inv_a[i] + 0.15]
    if not want_b or not want_a:
        return
    sc = exp.dynamics.effective_social()
    norms_on = norms_enabled(state, exp)
    symbols_on = bool(sc.allow_symbols)
    used: set[int] = set()
    for i in want_b:
        if i in used:
            continue
        best_j = -1
        best_d2 = rng_r2 + 1.0
        for j in want_a:
            if j == i or j in used:
                continue
            d2 = periodic_dist2(float(a.x[i]), float(a.y[i]), float(a.x[j]), float(a.y[j]), w, h)
            if d2 <= rng_r2 and d2 < best_d2:
                if norms_on and symbols_on:
                    trust_ij = 0.5 * (float(a.norms[i, 2]) + float(a.norms[j, 2]))
                    acc = partner_acceptance(a.symbol_vec[i], a.symbol_vec[j], trust_ij, True, True)
                    if acc < 0.55 and state.rngs["transmit"].random() >= acc:
                        continue
                best_d2 = d2
                best_j = j
        if best_j >= 0:
            # Strict atomic conservation swap
            a.inv_a[i] -= lot
            a.inv_a[best_j] += lot
            a.inv_b[best_j] -= lot
            a.inv_b[i] += lot
            used.add(i)
            used.add(best_j)
            state.trade_count += 1
            state.trade_volume += 2.0 * lot
            _append_fx(
                state,
                {
                    "kind": "trade",
                    "x1": round(float(a.x[i]), 2),
                    "y1": round(float(a.y[i]), 2),
                    "x2": round(float(a.x[best_j]), 2),
                    "y2": round(float(a.y[best_j]), 2),
                },
            )
            if (
                norms_on
                and symbols_on
                and sc.norm_drift_rate > 0.0
                and float(np.dot(a.symbol_vec[i], a.symbol_vec[best_j])) < 0.55
            ):
                delta_t = 0.25 * sc.norm_drift_rate
                a.norms[i, 2] = min(0.98, float(a.norms[i, 2]) + delta_t)
                a.norms[best_j, 2] = min(0.98, float(a.norms[best_j, 2]) + delta_t)
            if symbols_on and sc.symbol_drift_rate > 0.0:
                rs = 0.20 * sc.symbol_drift_rate
                vi = a.symbol_vec[i].copy()
                vj = a.symbol_vec[best_j].copy()
                ni = (1.0 - rs) * vi + rs * vj
                nj = (1.0 - rs) * vj + rs * vi
                ni_n = float(np.linalg.norm(ni))
                nj_n = float(np.linalg.norm(nj))
                if ni_n > 1e-12:
                    a.symbol_vec[i] = ni / ni_n
                if nj_n > 1e-12:
                    a.symbol_vec[best_j] = nj / nj_n


def _compute_dol(state: CivilizationWorldState) -> float:
    """Division of Labor index in [0, 1] measuring complementary role specialization."""
    if state.agents.n < 2 or not state.agent_role_uses:
        return 0.0
    specs: list[float] = []
    totals = np.zeros(3, dtype=np.float64)
    for aid in state.agents.ids.tolist():
        c = state.agent_role_uses.get(int(aid))
        if not c:
            continue
        tot = c[0] + c[1] + c[2]
        if tot < 2:
            continue
        arr = np.asarray(c, dtype=np.float64) / tot
        specs.append(float((np.max(arr) - 1.0 / 3.0) / (2.0 / 3.0)))
        totals += c
    if not specs or totals.sum() <= 0:
        return 0.0
    mean_spec = float(np.mean(specs))
    pop_shares = totals / totals.sum()
    nz = pop_shares[pop_shares > 0]
    pop_entropy = float(-np.sum(nz * np.log(nz)) / math.log(3.0))
    return float(np.clip(mean_spec * pop_entropy, 0.0, 1.0))


def step_world(
    state: CivilizationWorldState, exp: CivilizationWorldExperiment
) -> CivilizationWorldState:
    """Advance ``civilization_world`` by one deterministic tick."""
    next_tick = state.tick + 1
    state.tick = next_tick
    state.last_fx = []
    w, h = exp.world.width, exp.world.height
    dyn = exp.dynamics
    ecfg = dyn.ecology
    scfg = dyn.structures
    ccfg = dyn.culture
    soc_cfg = dyn.effective_social()
    norms_on = norms_enabled(state, exp)
    symbols_on = bool(soc_cfg.allow_symbols)

    # 1. Climate epoch & ecology update
    climate: ClimateSnapshot = compute_climate(
        next_tick, exp, state.climate_phase_offset, state.climate_override
    )
    if climate.epoch != state.current_climate:
        prev_ep = state.current_climate
        state.current_climate = climate.epoch
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            next_tick,
            state.era,
            "climate_shift",
            {"from": prev_ep, "to": climate.epoch, "temp_index": climate.temp_index},
        )
    step_ecology(state.eco, exp, climate, state.rngs["env"])

    # 2. Structure decay -> ancient ruins & ruin weathering (runs even when extinct!)
    prev_ruin_ids = {ru.ruin_id for ru in state.ruins}
    state.next_ruin_id, state.next_event_id = update_structures_and_ruins(
        state.structures,
        state.ruins,
        state.eco,
        exp,
        next_tick,
        state.era,
        state.next_ruin_id,
        state.chronicle,
        state.next_event_id,
    )
    for ru in state.ruins:
        if ru.ruin_id not in prev_ruin_ids:
            _append_fx(
                state,
                {"kind": "ruin_collapse", "x": round(float(ru.x), 2), "y": round(float(ru.y), 2)},
            )

    # 3. Post-extinction migrant reseeding onto intact roads and ancient ruins
    if state.agents.n == 0:
        state.extinct_ticks += 1
        if ecfg.allow_migration_reseed and state.extinct_ticks >= ecfg.reseed_wait_ticks:
            migrants = init_agents(
                exp,
                state.rngs["birth"],
                start_id=state.next_id,
                count=ecfg.reseed_count,
                border_spawn=True,
                birth_tick=next_tick,
            )
            state.agents = migrants
            state.next_id += migrants.n
            state.era += 1
            state.extinct_ticks = 0
            state.peak_population_era = migrants.n
            state.next_event_id = append_chronicle(
                state.chronicle,
                state.next_event_id,
                next_tick,
                state.era,
                "era_started",
                {
                    "population": migrants.n,
                    "ruins_present": len(state.ruins),
                    "climate": climate.epoch,
                },
            )
            if soc_cfg.allow_polities:
                state.polities, state.next_polity_id, state.next_event_id = cluster_polities(
                    state.agents.x,
                    state.agents.y,
                    state.agents.symbol_vec,
                    state.agents.norms,
                    state.agents.polity_id,
                    state.polities,
                    state.next_polity_id,
                    exp,
                    next_tick,
                    state.era,
                    state.chronicle,
                    state.next_event_id,
                    log_events=True,
                )
        if next_tick % dyn.compaction_interval == 0:
            compact_memory(state)
        return state

    state.extinct_ticks = 0
    a = state.agents
    energy_before = a.energy.copy()

    # 4. Sensory perception & policy choice
    sensors = compute_sensors(a, state.eco, state.structures, state.ruins, climate, exp)
    motif = active_motif(state, exp)
    actions, hidden, probs = choose_actions(a, sensors, state.rngs["policy"], motif=motif)

    # 5. Movement + emergent road carving + terrain elevation cost
    ix_now, iy_now = grid_cells(a.x, a.y, exp)
    elev_now = state.eco.elevation[iy_now, ix_now]
    road_now = state.eco.road[iy_now, ix_now]

    turn_left = actions == 0
    move_fwd = actions == 1
    turn_right = actions == 2
    a.heading[turn_left] = (a.heading[turn_left] + 0.55) % (2.0 * math.pi)
    a.heading[turn_right] = (a.heading[turn_right] - 0.55) % (2.0 * math.pi)

    if np.any(move_fwd):
        speed = 0.85 * (1.0 + 0.35 * road_now[move_fwd]) * (1.0 - 0.25 * elev_now[move_fwd])
        a.x[move_fwd] = (a.x[move_fwd] + speed * np.cos(a.heading[move_fwd])) % w
        a.y[move_fwd] = (a.y[move_fwd] + speed * np.sin(a.heading[move_fwd])) % h
        m_cost = (
            dyn.move_cost
            * (1.0 + 0.75 * elev_now[move_fwd])
            * (1.0 - scfg.road_speed_bonus * road_now[move_fwd])
        )
        a.energy[move_fwd] -= m_cost
        if scfg.allow_roads and scfg.road_deposition > 0.0:
            mx, my = grid_cells(a.x[move_fwd], a.y[move_fwd], exp)
            np.add.at(state.eco.road, (my, mx), scfg.road_deposition)
            np.clip(state.eco.road, 0.0, 1.0, out=state.eco.road)

    ix, iy = grid_cells(a.x, a.y, exp)

    # 6. Gathering (action 3) + Granary emergency feeding / surplus deposit
    gather_idx = np.flatnonzero(actions == 3).tolist()
    for i in gather_idx:
        gx, gy = int(ix[i]), int(iy[i])
        f_take = min(0.60, float(state.eco.food[gy, gx]))
        if f_take > 0.0:
            state.eco.food[gy, gx] -= f_take
            state.eco.ledger.consumed["food"] += f_take
            a.energy[i] += f_take * 1.18
        if a.inv_a[i] < 2.5:
            ma_take = min(0.42, float(state.eco.material_a[gy, gx]))
            if ma_take > 0.0:
                state.eco.material_a[gy, gx] -= ma_take
                a.inv_a[i] += ma_take
        if a.inv_b[i] < 2.5:
            mb_take = min(0.42, float(state.eco.material_b[gy, gx]))
            if mb_take > 0.0:
                state.eco.material_b[gy, gx] -= mb_take
                a.inv_b[i] += mb_take

    # Granary buffer interaction (automatic when passing near a granary)
    if scfg.allow_structures and state.structures:
        granaries = [st for st in state.structures if st.kind == "granary"]
        if granaries:
            for i in range(a.n):
                ax_i, ay_i = float(a.x[i]), float(a.y[i])
                for gr in granaries:
                    if periodic_dist2(ax_i, ay_i, gr.x, gr.y, w, h) <= 9.0:
                        if a.energy[i] < 3.8 and gr.food_store > 0.05:
                            eat = min(0.75, gr.food_store)
                            gr.food_store -= eat
                            state.eco.ledger.consumed["food"] += eat
                            a.energy[i] += eat * 1.25
                            gr.last_used_tick = next_tick
                            gr.uses += 1
                            break
                        dep_thresh = 6.5 - 1.5 * (float(a.norms[i, 1]) - 0.5) if norms_on else 6.5
                        if a.energy[i] > dep_thresh and gr.food_store < 18.0:
                            gx, gy = int(ix[i]), int(iy[i])
                            if state.eco.food[gy, gx] > 0.5:
                                max_dep = (
                                    0.45 * (0.75 + 0.5 * float(a.norms[i, 1])) if norms_on else 0.45
                                )
                                dep = min(
                                    max_dep,
                                    float(state.eco.food[gy, gx]) - 0.3,
                                    18.0 - gr.food_store,
                                )
                                if dep > 0.0:
                                    state.eco.food[gy, gx] -= dep
                                    gr.food_store += dep
                                    gr.last_used_tick = next_tick
                                    gr.uses += 1
                                    break

    # 7. Applying cultural DSL skills (action 4) + workshop bonus + invention/composition
    skill_idx = np.flatnonzero(actions == 4).tolist()
    workshops = [st for st in state.structures if st.kind == "workshop"]
    if ccfg.allow_culture:
        for i in skill_idx:
            slots = a.skills[i]
            aid = int(a.ids[i])
            # Pick best usable skill
            best_slot: SkillSlot | None = None
            best_proc: SkillProcedure | None = None
            best_gain = 0.0
            near_ws = any(
                periodic_dist2(float(a.x[i]), float(a.y[i]), ws.x, ws.y, w, h) <= 12.25
                for ws in workshops
            )
            role_cnt = state.agent_role_uses.get(aid, (0, 0, 0))
            for sl in slots:
                proc = state.registry.procedures.get(sl.skill_id)
                if proc is None:
                    continue
                avail = _available_for_skill(proc, float(a.inv_a[i]), float(a.inv_b[i]))
                if avail <= 0.0:
                    continue
                util = evaluate_skill_utility(proc, climate.phase)
                mult = _specialization_mult(
                    role_cnt, proc.target_resource, ccfg.specialization_bonus
                )
                if near_ws:
                    mult *= 1.35
                gain = avail * util * mult
                if gain > best_gain:
                    best_gain = gain
                    best_slot = sl
                    best_proc = proc

            if best_slot is not None and best_proc is not None:
                if best_proc.target_resource == 3:
                    use = min(0.40, float(a.inv_a[i]), float(a.inv_b[i]))
                    a.inv_a[i] -= use
                    a.inv_b[i] -= use
                    state.eco.ledger.consumed["material_a"] += use
                    state.eco.ledger.consumed["material_b"] += use
                    consumed_total = 2.0 * use
                elif best_proc.target_resource == 1:
                    use = min(0.60, float(a.inv_a[i]))
                    a.inv_a[i] -= use
                    state.eco.ledger.consumed["material_a"] += use
                    consumed_total = use
                else:
                    use = min(0.60, float(a.inv_b[i]))
                    a.inv_b[i] -= use
                    state.eco.ledger.consumed["material_b"] += use
                    consumed_total = use

                util = evaluate_skill_utility(best_proc, climate.phase)
                mult = _specialization_mult(
                    role_cnt, best_proc.target_resource, ccfg.specialization_bonus
                )
                if near_ws:
                    mult *= 1.35
                    for ws in workshops:
                        if periodic_dist2(float(a.x[i]), float(a.y[i]), ws.x, ws.y, w, h) <= 12.25:
                            ws.last_used_tick = next_tick
                            ws.uses += 1
                            break

                net_e = max(0.0, consumed_total * util * mult - 0.03)
                a.energy[i] += net_e
                best_slot.uses += 1
                state.skill_uses_total += 1
                state.net_utility_sum += net_e / max(1e-6, consumed_total)
                if best_proc.inventor_id in state.registry.inventor_death_tick:
                    state.skill_uses_post_death += 1
                c0, c1, c2 = role_cnt
                if best_proc.target_resource == 1:
                    state.agent_role_uses[aid] = (c0 + 1, c1, c2)
                elif best_proc.target_resource == 2:
                    state.agent_role_uses[aid] = (c0, c1 + 1, c2)
                else:
                    state.agent_role_uses[aid] = (c0, c1, c2 + 1)

            # Innovation: invent, refine, or compose two skills
            rng_t = state.rngs["tech"]
            new_proc: SkillProcedure | None = None
            if (
                ccfg.allow_composition
                and len(slots) >= 2
                and rng_t.random() < ccfg.composition_prob
            ):
                pair = _pick_composition_pair(slots, state.registry)
                if pair is not None:
                    new_proc = compose_skills(
                        pair[0],
                        pair[1],
                        skill_id=state.next_skill_id,
                        composer_id=aid,
                        tick=next_tick,
                        env_phase=climate.phase,
                        max_len=6,
                        allow_externalization=False,
                        rng_tech=rng_t,
                    )
            elif slots and rng_t.random() < ccfg.improvement_prob:
                base_sl = slots[int(rng_t.integers(0, len(slots)))]
                base_p = state.registry.procedures.get(base_sl.skill_id)
                if base_p is not None:
                    new_proc = improve_skill(
                        base_p,
                        skill_id=state.next_skill_id,
                        improver_id=aid,
                        tick=next_tick,
                        env_phase=climate.phase,
                        max_len=6,
                        rng_tech=rng_t,
                        allow_composition=ccfg.allow_composition,
                    )
            elif (
                a.inv_a[i] >= 0.25 or a.inv_b[i] >= 0.25
            ) and rng_t.random() < ccfg.invention_prob:
                target_r = 1 if a.inv_a[i] >= a.inv_b[i] else 2
                new_proc = invent_skill(
                    skill_id=state.next_skill_id,
                    inventor_id=aid,
                    tick=next_tick,
                    target_resource=target_r,
                    env_phase=climate.phase,
                    max_len=6,
                    rng_tech=rng_t,
                    allow_composition=ccfg.allow_composition,
                )

            if new_proc is not None:
                state.registry.register(new_proc)
                state.next_skill_id += 1
                learn_skill_into_slots(
                    slots,
                    new_proc.skill_id,
                    -1,
                    "invent",
                    next_tick,
                    ccfg.max_skills_per_agent,
                    state.registry,
                )
                if new_proc.depth > state.best_depth_seen and new_proc.depth >= 2:
                    state.best_depth_seen = new_proc.depth
                    state.next_event_id = append_chronicle(
                        state.chronicle,
                        state.next_event_id,
                        next_tick,
                        state.era,
                        "tech_breakthrough",
                        {
                            "skill_id": new_proc.skill_id,
                            "depth": new_proc.depth,
                            "efficiency": round(new_proc.efficiency, 2),
                            "ops": list(new_proc.ops),
                        },
                    )

    # 8. Build or maintain structures (action 5)
    if scfg.allow_structures:
        build_idx = np.flatnonzero(actions == 5).tolist()
        for i in build_idx:
            ax_i, ay_i = float(a.x[i]), float(a.y[i])
            # First check if near an existing structure to maintain / inscribe knowledge
            maintained = False
            for st in state.structures:
                if periodic_dist2(ax_i, ay_i, st.x, st.y, w, h) <= 9.0:
                    st.last_used_tick = next_tick
                    st.uses += 1
                    if st.kind == "library" and ccfg.allow_culture and a.skills[i]:
                        # Inscribe agent's deepest/best skill into the library (up to 4 tablets)
                        best_sid = max(
                            (
                                sl.skill_id
                                for sl in a.skills[i]
                                if sl.skill_id in state.registry.procedures
                            ),
                            key=lambda s: state.registry.procedures[s].efficiency,
                            default=None,
                        )
                        if best_sid is not None and best_sid not in st.inscribed_skills:
                            if len(st.inscribed_skills) < 4:
                                st.inscribed_skills.append(best_sid)
                            else:
                                worst_pos = min(
                                    range(len(st.inscribed_skills)),
                                    key=lambda p: (
                                        state.registry.procedures[st.inscribed_skills[p]].efficiency
                                        if st.inscribed_skills[p] in state.registry.procedures
                                        else -1.0
                                    ),
                                )
                                w_sid = st.inscribed_skills[worst_pos]
                                w_eff = (
                                    state.registry.procedures[w_sid].efficiency
                                    if w_sid in state.registry.procedures
                                    else -1.0
                                )
                                if state.registry.procedures[best_sid].efficiency > w_eff + 0.05:
                                    st.inscribed_skills[worst_pos] = best_sid
                    maintained = True
                    break
            if maintained:
                continue

            # Construct a new structure if materials & energy suffice and space is free
            build_e_thresh = max(3.5, 5.0 - 1.2 * (float(a.norms[i, 1]) - 0.5)) if norms_on else 5.0
            if (
                len(state.structures) < scfg.max_structures
                and a.inv_a[i] >= scfg.build_cost_a
                and a.inv_b[i] >= scfg.build_cost_b
                and a.energy[i] >= build_e_thresh
            ):
                too_close = any(
                    periodic_dist2(ax_i, ay_i, st.x, st.y, w, h) < 10.0 for st in state.structures
                )
                if too_close:
                    continue
                # Choose structure kind organically based on agent & local conditions
                inscribed: list[int] = []
                if ccfg.allow_culture and a.skills[i]:
                    best_sid = max(
                        (
                            sl.skill_id
                            for sl in a.skills[i]
                            if sl.skill_id in state.registry.procedures
                        ),
                        key=lambda s: state.registry.procedures[s].efficiency,
                        default=None,
                    )
                    if best_sid is not None and state.registry.procedures[best_sid].depth >= 1:
                        kind = "library"
                        inscribed = [best_sid]
                    else:
                        kind = (
                            "granary"
                            if float(state.eco.elevation[int(iy[i]), int(ix[i])]) < 0.45
                            else "workshop"
                        )
                else:
                    kind = (
                        "granary"
                        if float(state.eco.elevation[int(iy[i]), int(ix[i])]) < 0.45
                        else "workshop"
                    )

                a.inv_a[i] -= scfg.build_cost_a
                a.inv_b[i] -= scfg.build_cost_b
                a.energy[i] -= 0.25
                state.structures.append(
                    Structure(
                        struct_id=state.next_struct_id,
                        kind=kind,
                        x=ax_i,
                        y=ay_i,
                        built_tick=next_tick,
                        last_used_tick=next_tick,
                        builder_id=int(a.ids[i]),
                        era_built=state.era,
                        mass_a=scfg.build_cost_a,
                        mass_b=scfg.build_cost_b,
                        food_store=0.0,
                        inscribed_skills=inscribed,
                        uses=1,
                    )
                )
                state.next_struct_id += 1
                _append_fx(
                    state,
                    {
                        "kind": "build",
                        "x": round(ax_i, 2),
                        "y": round(ay_i, 2),
                        "struct_kind": str(kind),
                    },
                )
                if len(state.structures) >= 3 and state.settlement_logged_era < state.era:
                    state.settlement_logged_era = state.era
                    state.next_event_id = append_chronicle(
                        state.chronicle,
                        state.next_event_id,
                        next_tick,
                        state.era,
                        "settlement_founded",
                        {
                            "structures": len(state.structures),
                            "x": round(ax_i, 1),
                            "y": round(ay_i, 1),
                        },
                    )

        # Voluntary civic maintenance by high-civic citizens passing near active structures
        if norms_on and state.structures:
            civic_maintainers = np.flatnonzero((a.norms[:, 1] > 0.65) & (actions != 5)).tolist()
            for i in civic_maintainers:
                ax_i, ay_i = float(a.x[i]), float(a.y[i])
                for st in state.structures:
                    if (
                        next_tick - st.last_used_tick >= 10
                        and periodic_dist2(ax_i, ay_i, st.x, st.y, w, h) <= 9.0
                    ):
                        st.last_used_tick = next_tick
                        st.uses += 1
                        break

    # 9. Social teaching, Library learning, & Ancient Ruin Excavation (action 6 + proximity)
    if ccfg.allow_culture:
        living_skills_before = _active_skill_set(state)
        soc_idx = np.flatnonzero(actions == 6).tolist()
        tx_r2 = ccfg.transmission_range**2
        libraries = [st for st in state.structures if st.kind == "library" and st.inscribed_skills]

        for i in soc_idx:
            ax_i, ay_i = float(a.x[i]), float(a.y[i])
            # 9a. Excavate nearby ancient ruins!
            excavated = False
            if scfg.allow_ruins and state.ruins:
                for ru in state.ruins:
                    if (
                        ru.inscribed_skills
                        and periodic_dist2(ax_i, ay_i, ru.x, ru.y, w, h) <= tx_r2
                    ):
                        for sid in ru.inscribed_skills:
                            if learn_skill_into_slots(
                                a.skills[i],
                                sid,
                                0,  # external archaeological teacher marker (>=0)
                                "excavate",
                                next_tick,
                                ccfg.max_skills_per_agent,
                                state.registry,
                            ):
                                ru.excavations += 1
                                state.ruin_excavations += 1
                                excavated = True
                                was_rediscovered = sid not in living_skills_before
                                _append_fx(
                                    state,
                                    {
                                        "kind": "excavate",
                                        "x": round(float(ru.x), 2),
                                        "y": round(float(ru.y), 2),
                                        "rediscovered": was_rediscovered,
                                    },
                                )
                                if was_rediscovered:
                                    living_skills_before.add(sid)
                                    state.ruin_rediscoveries += 1
                                    proc = state.registry.procedures.get(sid)
                                    state.next_event_id = append_chronicle(
                                        state.chronicle,
                                        state.next_event_id,
                                        next_tick,
                                        state.era,
                                        "ruin_rediscovered",
                                        {
                                            "ruin_id": ru.ruin_id,
                                            "from_era": ru.era_built,
                                            "skill_id": sid,
                                            "depth": proc.depth if proc else 0,
                                            "x": round(ru.x, 1),
                                            "y": round(ru.y, 1),
                                        },
                                    )
                                break
                    if excavated:
                        break
            if excavated:
                continue

            # 9b. Learn from nearby Library
            learned_lib = False
            for lib in libraries:
                if periodic_dist2(ax_i, ay_i, lib.x, lib.y, w, h) <= tx_r2:
                    for sid in lib.inscribed_skills:
                        if learn_skill_into_slots(
                            a.skills[i],
                            sid,
                            lib.builder_id,
                            "library",
                            next_tick,
                            ccfg.max_skills_per_agent,
                            state.registry,
                        ):
                            lib.last_used_tick = next_tick
                            lib.uses += 1
                            learned_lib = True
                            break
                if learned_lib:
                    break
            if learned_lib:
                continue

            # 9c. Horizontal/oblique teaching to a nearby neighbor
            if a.skills[i] and a.energy[i] > ccfg.transmission_cost + 0.5:
                best_sid = max(
                    (sl.skill_id for sl in a.skills[i] if sl.skill_id in state.registry.procedures),
                    key=lambda s: state.registry.procedures[s].efficiency,
                    default=None,
                )
                if best_sid is not None:
                    # Sample a few neighbors deterministically
                    for j in range(a.n):
                        if j == i:
                            continue
                        if periodic_dist2(ax_i, ay_i, float(a.x[j]), float(a.y[j]), w, h) <= tx_r2:
                            if norms_on and symbols_on:
                                acc = partner_acceptance(
                                    a.symbol_vec[i],
                                    a.symbol_vec[j],
                                    float(a.norms[i, 2]),
                                    True,
                                    True,
                                )
                                if acc < 0.55 and state.rngs["transmit"].random() >= acc:
                                    continue
                            if learn_skill_into_slots(
                                a.skills[j],
                                best_sid,
                                int(a.ids[i]),
                                "horizontal",
                                next_tick,
                                ccfg.max_skills_per_agent,
                                state.registry,
                            ):
                                a.energy[i] -= ccfg.transmission_cost
                                a.energy[j] -= ccfg.transmission_cost
                                if symbols_on and soc_cfg.symbol_drift_rate > 0.0:
                                    rs = 0.5 * soc_cfg.symbol_drift_rate
                                    bl = (1.0 - rs) * a.symbol_vec[j] + rs * a.symbol_vec[i]
                                    bn = float(np.linalg.norm(bl))
                                    if bn > 1e-12:
                                        a.symbol_vec[j] = bl / bn
                                if norms_on and soc_cfg.norm_drift_rate > 0.0:
                                    rn = 0.5 * soc_cfg.norm_drift_rate
                                    a.norms[j] = np.clip(
                                        (1.0 - rn) * a.norms[j] + rn * a.norms[i], 0.02, 0.98
                                    )
                                break

    # 10. Local atomic barter exchange & in-world social norms/emblem dynamics
    _apply_local_barter(state, exp)
    if norms_on or symbols_on:
        e_pre = a.energy.copy() if norms_on else None
        sh_pre = a.norms[:, 0].copy() if norms_on else None
        d_trans, d_sanc = step_social_dynamics(
            a.x,
            a.y,
            a.energy,
            a.symbol_vec,
            a.norms,
            a.polity_id,
            state.structures,
            exp,
            norms_on=norms_on,
            symbols_on=symbols_on,
            rng_tx=state.rngs["transmit"],
        )
        state.altruistic_transfers += d_trans
        state.sanction_events += d_sanc
        if e_pre is not None and d_trans > 0:
            donors = np.flatnonzero((e_pre > 7.5) & (a.energy < e_pre - 1e-9)).tolist()
            recips = np.flatnonzero(a.energy > e_pre + 1e-9).tolist()
            if donors and recips:
                for rj in recips[:12]:
                    best_di = min(
                        donors,
                        key=lambda di: periodic_dist2(
                            float(a.x[di]), float(a.y[di]), float(a.x[rj]), float(a.y[rj]), w, h
                        ),
                    )
                    _append_fx(
                        state,
                        {
                            "kind": "share",
                            "x1": round(float(a.x[best_di]), 2),
                            "y1": round(float(a.y[best_di]), 2),
                            "x2": round(float(a.x[rj]), 2),
                            "y2": round(float(a.y[rj]), 2),
                        },
                    )
        if e_pre is not None and sh_pre is not None and d_sanc > 0:
            targets = np.flatnonzero(
                (a.energy < e_pre - 1e-9) & (a.norms[:, 0] > sh_pre + 0.02)
            ).tolist()
            for sj in targets[:12]:
                _append_fx(
                    state,
                    {
                        "kind": "sanction",
                        "x": round(float(a.x[sj]), 2),
                        "y": round(float(a.y[sj]), 2),
                    },
                )

    # 11. Metabolism, aging, lifetime REINFORCE update
    a.energy -= dyn.metabolism * climate.metabolism_mult
    a.age += 1
    delta_energy = a.energy - energy_before
    apply_lifetime_learning(a, hidden, probs, actions, delta_energy, exp)

    # 12. Reproduction (with optional vertical skill transmission)
    repro_idx = np.flatnonzero(a.energy >= dyn.reproduce_threshold)
    headroom = max(0, dyn.max_population - a.n)
    if repro_idx.size > 0 and headroom > 0:
        if repro_idx.size > headroom:
            repro_idx = repro_idx[:headroom]
        children = make_offspring(a, repro_idx, exp, next_tick, state.next_id, state.rngs["birth"])
        if ccfg.allow_culture:
            for c_i, p_i in enumerate(repro_idx.tolist()):
                p_slots = a.skills[p_i]
                if p_slots and state.rngs["transmit"].random() < float(a.gene_social[p_i]):
                    top_sid = max(
                        (sl.skill_id for sl in p_slots if sl.skill_id in state.registry.procedures),
                        key=lambda s: state.registry.procedures[s].efficiency,
                        default=None,
                    )
                    if top_sid is not None:
                        learn_skill_into_slots(
                            children.skills[c_i],
                            top_sid,
                            int(a.ids[p_i]),
                            "vertical",
                            next_tick,
                            ccfg.max_skills_per_agent,
                            state.registry,
                        )
        state.next_id += children.n
        state.births += children.n
        for bk in range(min(6, children.n)):
            _append_fx(
                state,
                {
                    "kind": "birth",
                    "x": round(float(children.x[bk]), 2),
                    "y": round(float(children.y[bk]), 2),
                },
            )
        state.agents = CivAgents.concat([a, children])
        a = state.agents

    # 13. Mortality (return dead inventories strictly to local soil)
    alive = (a.energy > 0.0) & (a.age <= dyn.max_age)
    dead_idx = np.flatnonzero(~alive)
    if dead_idx.size > 0:
        for d in dead_idx.tolist():
            did = int(a.ids[d])
            state.registry.mark_agent_died(did, next_tick)
            return_mass_to_soil(
                state.eco, exp, float(a.x[d]), float(a.y[d]), float(a.inv_a[d]), float(a.inv_b[d])
            )
            state.agent_role_uses.pop(did, None)
        state.deaths += int(dead_idx.size)
        state.agents = a.take(alive)

    # 14. Macro-history population collapse detection
    pop_now = state.agents.n
    if pop_now > state.peak_population_era:
        state.peak_population_era = pop_now
    if (
        state.peak_population_era >= 30
        and pop_now <= max(5, int(0.15 * state.peak_population_era))
        and state.collapse_logged_era < state.era
    ):
        state.collapse_logged_era = state.era
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            next_tick,
            state.era,
            "collapse",
            {
                "peak_population": state.peak_population_era,
                "remaining_population": pop_now,
                "climate": climate.epoch,
                "ruins": len(state.ruins),
            },
        )

    # 14b. Periodic emergent polity clustering (every 20 ticks when enabled)
    if soc_cfg.allow_polities and next_tick % POLITY_CLUSTER_INTERVAL == 0:
        state.polities, state.next_polity_id, state.next_event_id = cluster_polities(
            state.agents.x,
            state.agents.y,
            state.agents.symbol_vec,
            state.agents.norms,
            state.agents.polity_id,
            state.polities,
            state.next_polity_id,
            exp,
            next_tick,
            state.era,
            state.chronicle,
            state.next_event_id,
            log_events=True,
        )

    # 15. Periodic bounded memory compaction for infinite-horizon stability
    if next_tick % dyn.compaction_interval == 0:
        compact_memory(state)

    return state


def extract_metrics(
    state: CivilizationWorldState, exp: CivilizationWorldExperiment
) -> dict[str, Any]:
    """Passive metric readout for ``civilization_world``."""
    a = state.agents
    climate = compute_climate(state.tick, exp, state.climate_phase_offset, state.climate_override)
    s_food, s_a, s_b = structure_mass_totals(state.structures)
    r_a, r_b = ruin_mass_totals(state.ruins)
    residual = max_ledger_residual(
        state.eco,
        float(a.inv_a.sum()) if a.n else 0.0,
        float(a.inv_b.sum()) if a.n else 0.0,
        s_food,
        s_a,
        s_b,
        r_a,
        r_b,
    )
    living_skills = _active_skill_set(state)
    max_depth = max(
        (
            state.registry.procedures[sid].depth
            for sid in living_skills
            if sid in state.registry.procedures
        ),
        default=0,
    )
    mean_skills = float(sum(len(sl) for sl in a.skills) / a.n) if a.n > 0 else 0.0
    retention = (
        float(state.skill_uses_post_death / state.skill_uses_total)
        if state.skill_uses_total > 0
        else 0.0
    )
    tech_util = (
        float(state.net_utility_sum / state.skill_uses_total) if state.skill_uses_total > 0 else 0.0
    )
    road_cov = float(np.mean(state.eco.road > 0.12))
    mean_road = float(np.mean(state.eco.road))
    motif = active_motif(state, exp)
    brain_t = compute_brain_telemetry(a.brain_v, a.dw2, motif)
    social_m = compute_social_metrics(
        a.symbol_vec,
        a.norms,
        state.polities,
        state.altruistic_transfers,
        state.sanction_events,
        symbols_on=bool(exp.dynamics.effective_social().allow_symbols),
    )

    return {
        "population": float(a.n),
        "era": float(state.era),
        "births": float(state.births),
        "deaths": float(state.deaths),
        "mean_energy": float(a.energy.mean()) if a.n > 0 else None,
        "resource_ledger_residual": float(residual),
        "climate_temp_index": float(climate.temp_index),
        "climate_fertility": float(climate.fertility_mult),
        "road_coverage": road_cov,
        "mean_road_intensity": mean_road,
        "active_structures": float(len(state.structures)),
        "granaries": float(sum(1 for s in state.structures if s.kind == "granary")),
        "workshops": float(sum(1 for s in state.structures if s.kind == "workshop")),
        "libraries": float(sum(1 for s in state.structures if s.kind == "library")),
        "active_ruins": float(len(state.ruins)),
        "ruin_excavations": float(state.ruin_excavations),
        "ruin_rediscoveries": float(state.ruin_rediscoveries),
        "mean_skills_per_agent": mean_skills,
        "knowledge_diversity": float(len(living_skills)),
        "skill_retention_after_death": retention,
        "improvement_depth": float(max_depth),
        "tech_utility": tech_util,
        "trade_count": float(state.trade_count),
        "division_of_labor_index": _compute_dol(state),
        "brain_mean_activity": float(brain_t["brain_mean_activity"]),
        "brain_synchrony": float(brain_t["brain_synchrony"]),
        "brain_plasticity_norm": float(brain_t["brain_plasticity_norm"]),
        "brain_wiring_intact": float(brain_t["brain_wiring_intact"]),
        **social_m,
    }
