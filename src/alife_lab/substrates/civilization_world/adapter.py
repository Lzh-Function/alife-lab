"""``SubstrateAdapter`` implementation for ``civilization_world`` (ADR 0057)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from alife_lab import API_CONTRACT_VERSION
from alife_lab.core.spec import CivilizationWorldExperiment, ExperimentSpec
from alife_lab.substrates.base import Capabilities, MetricDefinition, PluginManifest
from alife_lab.substrates.civilization_world import codecs, interventions, model
from alife_lab.substrates.civilization_world.brain import compute_brain_telemetry
from alife_lab.substrates.civilization_world.ecology import compute_climate, ledger_residuals
from alife_lab.substrates.civilization_world.model import CivilizationWorldState
from alife_lab.substrates.civilization_world.polities import (
    compute_social_metrics,
    emblem_vec_to_hex,
)
from alife_lab.substrates.civilization_world.structures import (
    periodic_dist2,
    ruin_mass_totals,
    structure_mass_totals,
)

_M = MetricDefinition
_METRICS = (
    _M(
        "population",
        "metric.population",
        "agents",
        "tick",
        "Current number of living citizens.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "era",
        "metric.era",
        "era",
        "tick",
        "Current civilizational era (increments on migration reseeding).",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "births",
        "metric.births",
        "count",
        "tick",
        "Cumulative births.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "deaths",
        "metric.deaths",
        "count",
        "tick",
        "Cumulative deaths.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "mean_energy",
        "metric.mean_energy",
        "energy",
        "tick",
        "Mean citizen energy.",
        "none",
        "every tick",
        1,
        "null without agents",
    ),
    _M(
        "resource_ledger_residual",
        "metric.resource_ledger_residual",
        "mass",
        "tick",
        "Max conservation residual across terrain, citizens, structures, and ruins.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "climate_temp_index",
        "metric.climate_temp_index",
        "index",
        "tick",
        "Climate temperature index (-1 cold to +1 hot).",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "climate_fertility",
        "metric.climate_fertility",
        "ratio",
        "tick",
        "Current climate food regeneration multiplier.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "road_coverage",
        "metric.road_coverage",
        "fraction",
        "tick",
        "Share of terrain tiles with established roads (>0.12).",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "mean_road_intensity",
        "metric.mean_road_intensity",
        "index",
        "tick",
        "Mean road wear intensity across the terrain.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "active_structures",
        "metric.active_structures",
        "count",
        "tick",
        "Active granaries, workshops, and libraries.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "granaries",
        "metric.granaries",
        "count",
        "tick",
        "Active granary structures.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "workshops",
        "metric.workshops",
        "count",
        "tick",
        "Active workshop structures.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "libraries",
        "metric.libraries",
        "count",
        "tick",
        "Active library/archive structures.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "active_ruins",
        "metric.active_ruins",
        "count",
        "tick",
        "Ancient ruins currently standing on the terrain.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "ruin_excavations",
        "metric.ruin_excavations",
        "count",
        "tick",
        "Cumulative skill acquisitions from ancient ruins.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "ruin_rediscoveries",
        "metric.ruin_rediscoveries",
        "count",
        "tick",
        "Cumulative rediscoveries of extinct ancient skills from ruins.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "mean_skills_per_agent",
        "metric.mean_skills_per_agent",
        "skills",
        "tick",
        "Mean cultural skills carried per citizen.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "knowledge_diversity",
        "metric.knowledge_diversity",
        "skills",
        "tick",
        "Distinct cultural procedures held by living citizens.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "skill_retention_after_death",
        "metric.skill_retention_after_death",
        "fraction",
        "tick",
        "Share of skill uses whose original inventor has already died.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "improvement_depth",
        "metric.improvement_depth",
        "steps",
        "tick",
        "Maximum cumulative improvement depth among living skills.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "tech_utility",
        "metric.tech_utility",
        "energy/unit",
        "tick",
        "Mean net energetic efficiency of executed procedures.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "trade_count",
        "metric.trade_count",
        "trades",
        "tick",
        "Cumulative local barter exchanges.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "division_of_labor_index",
        "metric.division_of_labor_index",
        "index",
        "tick",
        "Division of labor index across material roles.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "brain_mean_activity",
        "metric.brain_mean_activity",
        "activity",
        "tick",
        "Mean absolute recurrent neural membrane activity across citizens.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "brain_synchrony",
        "metric.brain_synchrony",
        "index",
        "tick",
        "Population neural coherence across connectome motif neurons.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "brain_plasticity_norm",
        "metric.brain_plasticity_norm",
        "norm",
        "tick",
        "Mean lifetime synaptic plasticity magnitude (non-heritable dw2).",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "brain_wiring_intact",
        "metric.brain_wiring_intact",
        "flag",
        "tick",
        "1 when biological connectome wiring is intact, 0 when shuffled or MLP.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "polity_count",
        "metric.polity_count",
        "polities",
        "tick",
        "Number of active emergent spatial-cultural polity clusters.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "largest_polity_share",
        "metric.largest_polity_share",
        "fraction",
        "tick",
        "Share of living citizens belonging to the largest emergent polity.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "cultural_polarization",
        "metric.cultural_polarization",
        "index",
        "tick",
        "Emblem vector dispersion across living citizens (0 uniform, 1 maximally polarized).",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "norm_generosity_mean",
        "metric.norm_generosity_mean",
        "index",
        "tick",
        "Population mean sharing/generosity social norm in [0, 1].",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "norm_trust_mean",
        "metric.norm_trust_mean",
        "index",
        "tick",
        "Population mean out-group trust social norm in [0, 1].",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "norm_civic_mean",
        "metric.norm_civic_mean",
        "index",
        "tick",
        "Population mean civic investment social norm in [0, 1].",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "norm_sanction_mean",
        "metric.norm_sanction_mean",
        "index",
        "tick",
        "Population mean peer sanction social norm in [0, 1].",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "altruistic_transfers",
        "metric.altruistic_transfers",
        "count",
        "tick",
        "Cumulative voluntary energy sharing transfers to needy neighbors.",
        "none",
        "every tick",
        1,
        "never null",
    ),
    _M(
        "sanction_events",
        "metric.sanction_events",
        "count",
        "tick",
        "Cumulative costly peer sanctions applied to low-sharing free-riders.",
        "none",
        "every tick",
        1,
        "never null",
    ),
)

CIVILIZATION_WORLD_MANIFEST = PluginManifest(
    plugin_id="alife_lab.substrates.civilization_world",
    plugin_version="0.3.0",
    api_contract_version=API_CONTRACT_VERSION,
    kind="substrate",
    slug="civilization_world",
    display_name_key="substrate.civilization_world",
    scientific_modes=("exploratory",),
    capabilities=Capabilities(
        state_kind="particles",
        clock_unit="tick",
        supports_pause=True,
        supports_interventions=True,
        supports_inspection=True,
        supports_lineage=True,
        supports_differentiation=False,
        supports_checkpoint=True,
        supports_deterministic_cpu=True,
        intervention_types=(
            "add_resource",
            "trigger_climate_shift",
            "destroy_ruins",
            "erase_ruin_inscriptions",
            "erase_culture",
            "forbid_exchange",
            "seed_migrants",
            "shuffle_wiring",
            "abolish_norms",
            "shuffle_symbols",
        ),
    ),
    backends=("numpy",),
    gpu_required=False,
    serialize_version=codecs.SERIALIZE_VERSION,
    metrics=_METRICS,
    reference={
        "model_class": "exploratory_endless_civilization",
        "adr": "docs/decisions/0057-endless-mode-and-civilization-world.md",
    },
    backend_numeric_policies={"numpy": ("float64_numpy",)},
)


def _exp(spec: ExperimentSpec) -> CivilizationWorldExperiment:
    body = spec.experiment
    if not isinstance(body, CivilizationWorldExperiment):
        raise TypeError(f"expected CivilizationWorldExperiment, got {type(body).__name__}")
    return body


class CivilizationWorldAdapter:
    @property
    def manifest(self) -> PluginManifest:
        return CIVILIZATION_WORLD_MANIFEST

    def initialize(self, spec: ExperimentSpec) -> CivilizationWorldState:
        return model.init_world(_exp(spec))

    def step(self, state: CivilizationWorldState, spec: ExperimentSpec) -> CivilizationWorldState:
        return model.step_world(state, _exp(spec))

    def render(self, state: CivilizationWorldState) -> tuple[dict[str, Any], bytes]:
        return codecs.render_frame(state)

    def metrics(self, state: CivilizationWorldState, spec: ExperimentSpec) -> dict[str, Any]:
        all_m = model.extract_metrics(state, _exp(spec))
        wanted = set(_exp(spec).observations.metrics)
        return {k: v for k, v in all_m.items() if k in wanted}

    def apply_intervention(
        self,
        state: CivilizationWorldState,
        spec: ExperimentSpec,
        kind: str,
        payload: dict[str, Any],
    ) -> tuple[CivilizationWorldState, dict[str, Any]]:
        receipt = interventions.apply_intervention(state, kind, payload, _exp(spec))
        return state, receipt

    def serialize_state(self, state: CivilizationWorldState) -> dict[str, Any]:
        return codecs.serialize_state(state)

    def deserialize_state(
        self, payload: dict[str, Any], spec: ExperimentSpec
    ) -> CivilizationWorldState:
        return codecs.deserialize_state(payload, _exp(spec))

    def state_distance(
        self, a: CivilizationWorldState, b: CivilizationWorldState
    ) -> dict[str, Any]:
        food_l2 = float(math.sqrt(float(((a.eco.food - b.eco.food) ** 2).mean())))
        road_l2 = float(math.sqrt(float(((a.eco.road - b.eco.road) ** 2).mean())))
        pop_diff = abs(a.agents.n - b.agents.n)
        exact = (
            a.tick == b.tick
            and a.era == b.era
            and a.wiring_override == b.wiring_override
            and a.norms_override == b.norms_override
            and a.next_polity_id == b.next_polity_id
            and a.altruistic_transfers == b.altruistic_transfers
            and a.sanction_events == b.sanction_events
            and a.agents.n == b.agents.n
            and len(a.structures) == len(b.structures)
            and len(a.ruins) == len(b.ruins)
            and len(a.polities) == len(b.polities)
            and np.array_equal(a.eco.food, b.eco.food)
            and np.array_equal(a.eco.road, b.eco.road)
            and np.array_equal(a.agents.ids, b.agents.ids)
            and np.array_equal(a.agents.energy, b.agents.energy)
            and np.array_equal(a.agents.brain_v, b.agents.brain_v)
            and np.array_equal(a.agents.symbol_vec, b.agents.symbol_vec)
            and np.array_equal(a.agents.norms, b.agents.norms)
            and np.array_equal(a.agents.polity_id, b.agents.polity_id)
        )
        return {
            "metric": "food_road_l2",
            "value": food_l2 + road_l2,
            "exact_equal": bool(exact),
            "food_l2": food_l2,
            "road_l2": road_l2,
            "population_diff": pop_diff,
            "ruins_diff": abs(len(a.ruins) - len(b.ruins)),
        }

    def inspect(
        self,
        state: CivilizationWorldState,
        spec: ExperimentSpec,
        query: dict[str, Any],
    ) -> dict[str, Any]:
        exp = _exp(spec)
        q = query or {}
        w, h = exp.world.width, exp.world.height
        climate = compute_climate(
            state.tick, exp, state.climate_phase_offset, state.climate_override
        )
        s_food, s_a, s_b = structure_mass_totals(state.structures)
        r_a, r_b = ruin_mass_totals(state.ruins)
        a = state.agents
        residuals = ledger_residuals(
            state.eco,
            float(a.inv_a.sum()) if a.n else 0.0,
            float(a.inv_b.sum()) if a.n else 0.0,
            s_food,
            s_a,
            s_b,
            r_a,
            r_b,
        )
        exchange_on = (
            exp.dynamics.culture.allow_exchange
            if state.exchange_override is None
            else bool(state.exchange_override)
        )
        motif = model.active_motif(state, exp)
        brain_t = compute_brain_telemetry(a.brain_v, a.dw2, motif)
        ctrl = exp.dynamics.controller
        brain_info: dict[str, Any] = {
            "controller_kind": ctrl.kind,
            "connectome_source": motif.source if motif is not None else None,
            "shuffled": motif.shuffled if motif is not None else False,
            "wiring_override": state.wiring_override,
            "chem_edge_count": motif.chem_edge_count if motif is not None else 0,
            "gap_edge_count": motif.gap_edge_count if motif is not None else 0,
            "pack_digest": motif.pack_digest if motif is not None else None,
            "neuron_names": (
                list(motif.neuron_names)
                if motif is not None
                else [f"H{k}" for k in range(ctrl.hidden_units)]
            ),
            "neuron_roles": (
                list(motif.neuron_roles) if motif is not None else ["hidden"] * ctrl.hidden_units
            ),
            "per_neuron_mean": brain_t["per_neuron_mean"],
            "mean_activity": round(float(brain_t["brain_mean_activity"]), 4),
            "synchrony": round(float(brain_t["brain_synchrony"]), 4),
            "plasticity_norm": round(float(brain_t["brain_plasticity_norm"]), 4),
        }
        soc_cfg = exp.dynamics.effective_social()
        norms_on = model.norms_enabled(state, exp)
        symbols_on = bool(soc_cfg.allow_symbols)
        social_m = compute_social_metrics(
            a.symbol_vec,
            a.norms,
            state.polities,
            state.altruistic_transfers,
            state.sanction_events,
            symbols_on=symbols_on,
        )
        social_info: dict[str, Any] = {
            "polities_enabled": bool(soc_cfg.allow_polities),
            "norms_enabled": bool(norms_on),
            "symbols_enabled": bool(symbols_on),
            "polity_count": len(state.polities),
            "largest_polity_share": round(float(social_m["largest_polity_share"]), 4),
            "cultural_polarization": round(float(social_m["cultural_polarization"]), 4),
            "altruistic_transfers": int(state.altruistic_transfers),
            "sanction_events": int(state.sanction_events),
            "mean_norms": {
                "sharing": round(float(social_m["norm_generosity_mean"]), 4),
                "civic": round(float(social_m["norm_civic_mean"]), 4),
                "trust": round(float(social_m["norm_trust_mean"]), 4),
                "sanction": round(float(social_m["norm_sanction_mean"]), 4),
            },
            "polities": [p.to_inspect_dict() for p in state.polities[:24]],
        }
        out: dict[str, Any] = {
            "substrate": "civilization_world",
            "tick": int(state.tick),
            "era": int(state.era),
            "climate": {
                "epoch": climate.epoch,
                "fertility_mult": climate.fertility_mult,
                "metabolism_mult": climate.metabolism_mult,
                "mineral_mult": climate.mineral_mult,
                "temp_index": climate.temp_index,
                "override": state.climate_override,
            },
            "brain": brain_info,
            "social": social_info,
            "exchange_enabled": exchange_on,
            "ledger_residuals": residuals,
            "summary": {
                "population": int(a.n),
                "era": int(state.era),
                "structures": len(state.structures),
                "granaries": sum(1 for s in state.structures if s.kind == "granary"),
                "workshops": sum(1 for s in state.structures if s.kind == "workshop"),
                "libraries": sum(1 for s in state.structures if s.kind == "library"),
                "ruins": len(state.ruins),
                "ruin_excavations": int(state.ruin_excavations),
                "ruin_rediscoveries": int(state.ruin_rediscoveries),
                "road_coverage": float((state.eco.road > 0.12).mean()),
                "trade_count": int(state.trade_count),
                "best_depth": int(state.best_depth_seen),
                "registry_size": len(state.registry.procedures),
            },
            "structures": [st.to_json() for st in state.structures[:48]],
            "ruins": [ru.to_json() for ru in state.ruins[:48]],
            "chronicle": [ev.to_json() for ev in reversed(state.chronicle[-60:])],
        }

        if "x" in q and "y" in q and a.n > 0:
            size = exp.world.resolution * codecs.RENDER_SCALE
            qx = (float(q["x"]) / max(1, size)) * w if float(q["x"]) > w else float(q["x"])
            qy = (float(q["y"]) / max(1, size)) * h if float(q["y"]) > h else float(q["y"])
            best_i = min(
                range(a.n),
                key=lambda i: periodic_dist2(float(a.x[i]), float(a.y[i]), qx, qy, w, h),
            )
            skills_info = []
            for sl in a.skills[best_i]:
                proc = state.registry.procedures.get(sl.skill_id)
                skills_info.append(
                    {
                        "skill_id": sl.skill_id,
                        "mode": sl.mode,
                        "uses": sl.uses,
                        "depth": proc.depth if proc else 0,
                        "efficiency": round(proc.efficiency, 2) if proc else 0.0,
                        "ops": list(proc.ops) if proc else [],
                    }
                )
            polity_hex_map = {p.polity_id: p.emblem_hex for p in state.polities}
            ag_pid = int(a.polity_id[best_i])
            ag_hex: str | None = (
                polity_hex_map.get(ag_pid) or emblem_vec_to_hex(a.symbol_vec[best_i])
                if ag_pid >= 0
                else None
            )
            out["civ_agent"] = {
                "id": int(a.ids[best_i]),
                "parent": int(a.parent[best_i]),
                "age": int(a.age[best_i]),
                "energy": round(float(a.energy[best_i]), 3),
                "inv_a": round(float(a.inv_a[best_i]), 3),
                "inv_b": round(float(a.inv_b[best_i]), 3),
                "brain_v": [round(float(v), 3) for v in a.brain_v[best_i]],
                "neuron_names": brain_info["neuron_names"],
                "polity_id": ag_pid,
                "emblem_hex": ag_hex,
                "norms": {
                    "sharing": round(float(a.norms[best_i, 0]), 3),
                    "civic": round(float(a.norms[best_i, 1]), 3),
                    "trust": round(float(a.norms[best_i, 2]), 3),
                    "sanction": round(float(a.norms[best_i, 3]), 3),
                },
                "skills": skills_info,
            }
        return out
