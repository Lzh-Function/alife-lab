"""Tick-boundary causal interventions for ``civilization_world`` (ADR 0057)."""

from __future__ import annotations

import math
from typing import Any

from alife_lab.core.spec import CivilizationWorldExperiment
from alife_lab.substrates.civilization_world.agents import CivAgents, init_agents
from alife_lab.substrates.civilization_world.ecology import CLIMATE_EPOCHS
from alife_lab.substrates.civilization_world.model import CivilizationWorldState, norms_enabled
from alife_lab.substrates.civilization_world.polities import cluster_polities
from alife_lab.substrates.civilization_world.structures import (
    append_chronicle,
    return_mass_to_soil,
)


def apply_intervention(
    state: CivilizationWorldState,
    kind: str,
    payload: dict[str, Any],
    exp: CivilizationWorldExperiment,
) -> dict[str, Any]:
    """Apply a documented tick-boundary causal intervention preserving mass conservation."""
    if kind == "trigger_climate_shift":
        epoch = payload.get("epoch")
        if epoch == "auto" or epoch is None:
            if epoch == "auto":
                state.climate_override = None
                return {"climate_override": None, "phase_offset": state.climate_phase_offset}
            # Advance to next distinct epoch immediately via phase shift / cycle
            idx = (
                CLIMATE_EPOCHS.index(state.current_climate)
                if state.current_climate in CLIMATE_EPOCHS
                else 0
            )
            nxt = CLIMATE_EPOCHS[(idx + 1) % len(CLIMATE_EPOCHS)]
            state.climate_override = nxt
            prev = state.current_climate
            state.current_climate = nxt
            state.next_event_id = append_chronicle(
                state.chronicle,
                state.next_event_id,
                state.tick,
                state.era,
                "climate_shift",
                {"from": prev, "to": nxt, "intervention": True},
            )
            return {"from": prev, "to": nxt}
        if str(epoch) not in CLIMATE_EPOCHS:
            raise ValueError(f"unknown climate epoch {epoch!r}")
        prev = state.current_climate
        state.climate_override = str(epoch)
        state.current_climate = str(epoch)
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            state.tick,
            state.era,
            "climate_shift",
            {"from": prev, "to": str(epoch), "intervention": True},
        )
        return {"from": prev, "to": str(epoch)}

    if kind == "destroy_ruins":
        removed = len(state.ruins)
        for ru in state.ruins:
            return_mass_to_soil(state.eco, exp, ru.x, ru.y, ru.mass_a, ru.mass_b)
        state.ruins.clear()
        return {"ruins_destroyed": removed}

    if kind == "erase_ruin_inscriptions":
        # Erase sealed knowledge tablets inside ruins while preserving 100% of ruin mass/locations.
        ruins_affected = 0
        skills_erased = 0
        for ru in state.ruins:
            if ru.inscribed_skills:
                skills_erased += len(ru.inscribed_skills)
                ru.inscribed_skills.clear()
                ruins_affected += 1
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            state.tick,
            state.era,
            "ruin_inscriptions_erased",
            {
                "count": ruins_affected,
                "ruins_affected": ruins_affected,
                "skills_erased": skills_erased,
                "intervention": True,
            },
        )
        return {"ruins_affected": ruins_affected, "skills_erased": skills_erased}

    if kind == "erase_culture":
        cleared = sum(len(sl) for sl in state.agents.skills)
        state.agents.skills = [[] for _ in range(state.agents.n)]
        return {"skills_cleared": cleared, "agents_affected": state.agents.n}

    if kind == "forbid_exchange":
        if "enabled" in payload:
            state.exchange_override = bool(payload["enabled"])
        elif "allow" in payload:
            state.exchange_override = bool(payload["allow"])
        else:
            cur = (
                exp.dynamics.culture.allow_exchange
                if state.exchange_override is None
                else bool(state.exchange_override)
            )
            state.exchange_override = not cur
        return {"exchange_enabled": bool(state.exchange_override)}

    if kind == "seed_migrants":
        req = int(payload.get("count", exp.dynamics.ecology.reseed_count))
        headroom = max(0, exp.dynamics.max_population - state.agents.n)
        n_spawn = min(max(1, req), headroom)
        if n_spawn <= 0:
            return {"spawned": 0}
        was_extinct = state.agents.n == 0
        force_new_era = bool(payload.get("new_era", False))
        migrants = init_agents(
            exp,
            state.rngs["birth"],
            start_id=state.next_id,
            count=n_spawn,
            border_spawn=True,
            birth_tick=state.tick,
        )
        state.agents = (
            CivAgents.concat([state.agents, migrants]) if state.agents.n > 0 else migrants
        )
        state.next_id += n_spawn
        if was_extinct or force_new_era:
            state.era += 1
            state.next_event_id = append_chronicle(
                state.chronicle,
                state.next_event_id,
                state.tick,
                state.era,
                "era_started",
                {
                    "population": state.agents.n,
                    "migrants": n_spawn,
                    "climate": state.current_climate,
                    "intervention": True,
                },
            )
        return {
            "spawned": n_spawn,
            "era": state.era,
            "era_incremented": was_extinct or force_new_era,
        }

    if kind == "add_resource":
        r = exp.world.resolution
        x = float(payload.get("x", 0.5 * exp.world.width))
        y = float(payload.get("y", 0.5 * exp.world.height))
        # Support both world coordinates and normalized/pixel brush coordinates cleanly
        if "nx" in payload and "ny" in payload:
            ix = math.floor(float(payload["nx"]) * r) % r
            iy = math.floor(float(payload["ny"]) * r) % r
        else:
            ix = math.floor(x / exp.world.width * r) % r
            iy = math.floor(y / exp.world.height * r) % r
        res_kind = str(payload.get("resource", "food"))
        amount = max(0.0, min(20.0, float(payload.get("amount", 2.0))))
        radius = max(0, min(5, int(payload.get("radius", 1))))
        cap_map = {
            "food": exp.dynamics.ecology.food_capacity,
            "material_a": exp.dynamics.ecology.material_a_capacity,
            "material_b": exp.dynamics.ecology.material_b_capacity,
        }
        if res_kind not in cap_map:
            raise ValueError(f"unknown resource {res_kind!r}")
        arr = state.eco.grid(res_kind)
        cap = cap_map[res_kind]
        total_added = 0.0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                tx = (ix + dx) % r
                ty = (iy + dy) % r
                room = max(0.0, float(cap - arr[ty, tx]))
                add = min(amount, room)
                arr[ty, tx] += add
                total_added += add
        state.eco.ledger.inflow[res_kind] += total_added
        return {"resource": res_kind, "added": total_added}

    if kind == "shuffle_wiring":
        ctrl = exp.dynamics.controller
        if ctrl.kind == "mlp":
            raise ValueError("shuffle_wiring requires a connectome controller")
        cur_shuffled = (
            ctrl.kind == "connectome_shuffled"
            if state.wiring_override is None
            else bool(state.wiring_override)
        )
        new_shuffled = bool(payload["shuffled"]) if "shuffled" in payload else (not cur_shuffled)
        state.wiring_override = new_shuffled
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            state.tick,
            state.era,
            "wiring_shifted",
            {
                "shuffled": new_shuffled,
                "source": ctrl.effective_connectome_source(),
                "intervention": True,
            },
        )
        return {
            "shuffled": new_shuffled,
            "source": ctrl.effective_connectome_source(),
        }

    if kind == "abolish_norms":
        cur_on = norms_enabled(state, exp)
        new_on = bool(payload["enabled"]) if "enabled" in payload else (not cur_on)
        state.norms_override = new_on
        agents_reset = 0
        if not new_on:
            agents_reset = state.agents.n
            if agents_reset > 0:
                state.agents.norms[:] = 0.5
            for p in state.polities:
                p.mean_norms = (0.5, 0.5, 0.5, 0.5)
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            state.tick,
            state.era,
            "norms_abolished",
            {
                "cleared_agents": int(agents_reset),
                "norms_enabled": bool(new_on),
                "intervention": True,
            },
        )
        return {
            "norms_enabled": bool(new_on),
            "agents_reset": int(agents_reset),
        }

    if kind == "shuffle_symbols":
        n_ag = state.agents.n
        if n_ag > 1:
            perm = state.rngs["transmit"].permutation(n_ag)
            state.agents.symbol_vec = state.agents.symbol_vec[perm].copy()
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
                state.tick,
                state.era,
                state.chronicle,
                state.next_event_id,
                log_events=True,
            )
        state.next_event_id = append_chronicle(
            state.chronicle,
            state.next_event_id,
            state.tick,
            state.era,
            "symbols_shuffled",
            {
                "agents_shuffled": int(n_ag),
                "polity_count": len(state.polities),
                "intervention": True,
            },
        )
        return {
            "agents_shuffled": int(n_ag),
            "polity_count": len(state.polities),
        }

    raise ValueError(f"unsupported civilization_world intervention {kind!r}")
