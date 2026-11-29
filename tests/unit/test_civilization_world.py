"""Unit, conservation, determinism, rediscovery, and endurance tests for civilization_world."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from alife_lab.core.spec import ExperimentSpec
from alife_lab.service.catalog import load_presets
from alife_lab.substrates import get_adapter
from alife_lab.substrates.civilization_world.structures import MAX_CHRONICLE, Ruin, Structure
from alife_lab.substrates.cultural_world.memory import SkillProcedure

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _preset(pid: str) -> ExperimentSpec:
    presets = load_presets(CONFIGS_DIR)
    assert pid in presets, f"missing preset {pid}"
    return presets[pid].spec


@pytest.mark.parametrize(
    "preset_id",
    [
        "civilization_world_endless",
        "civilization_world_no_ruins",
        "civilization_world_no_roads",
        "civilization_world_stationary_climate",
        "civilization_world_no_culture",
    ],
)
def test_conservation_and_controls_all_presets(preset_id: str) -> None:
    spec = _preset(preset_id)
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)

    for _ in range(160):
        state = ad.step(state, spec)

    m = ad.metrics(state, spec)
    assert m["resource_ledger_residual"] < 1e-8
    assert m["population"] > 0

    header, raw = ad.render(state)
    assert header["codec"] == "field_u8"
    assert header["channels"] == 3
    assert len(raw) == header["width"] * header["height"] * 3

    if preset_id == "civilization_world_no_roads":
        assert m["road_coverage"] == 0.0
        assert m["mean_road_intensity"] == 0.0
    elif preset_id == "civilization_world_no_ruins":
        assert m["active_ruins"] == 0.0
    elif preset_id == "civilization_world_stationary_climate":
        assert state.current_climate == "temperate"
    elif preset_id == "civilization_world_no_culture":
        assert m["mean_skills_per_agent"] == 0.0
        assert m["knowledge_diversity"] == 0.0
        assert m["trade_count"] == 0.0


def test_checkpoint_roundtrip_bit_exact() -> None:
    spec = _preset("civilization_world_endless")
    ad = get_adapter("civilization_world")
    st_a = ad.initialize(spec)
    for _ in range(80):
        st_a = ad.step(st_a, spec)

    payload = ad.serialize_state(st_a)
    st_b = ad.deserialize_state(payload, spec)
    dist0 = ad.state_distance(st_a, st_b)
    assert dist0["exact_equal"] is True

    for _ in range(60):
        st_a = ad.step(st_a, spec)
        st_b = ad.step(st_b, spec)

    dist1 = ad.state_distance(st_a, st_b)
    assert dist1["exact_equal"] is True
    assert ad.metrics(st_a, spec) == ad.metrics(st_b, spec)


def test_interventions_preserve_conservation() -> None:
    spec = _preset("civilization_world_endless")
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)
    for _ in range(120):
        state = ad.step(state, spec)

    # 1. Trigger climate shift to ice_age, then back to auto
    state, rc1 = ad.apply_intervention(state, spec, "trigger_climate_shift", {"epoch": "ice_age"})
    assert rc1["to"] == "ice_age"
    state = ad.step(state, spec)
    assert state.current_climate == "ice_age"

    state, rc2 = ad.apply_intervention(state, spec, "trigger_climate_shift", {"epoch": "auto"})
    assert rc2["climate_override"] is None

    # 2. Add resources spatially
    state, rc3 = ad.apply_intervention(
        state, spec, "add_resource", {"x": 20.0, "y": 20.0, "radius": 4.0, "amount": 0.4}
    )
    assert rc3["added"] >= 0.0

    # 3. Forbid & re-allow barter exchange
    state, rc4 = ad.apply_intervention(state, spec, "forbid_exchange", {"enabled": False})
    assert rc4["exchange_enabled"] is False
    trades_before = state.trade_count
    for _ in range(15):
        state = ad.step(state, spec)
    assert state.trade_count == trades_before

    # 4. Seed migrants
    pop_before = state.agents.n
    state, rc5 = ad.apply_intervention(state, spec, "seed_migrants", {"count": 10})
    assert rc5["spawned"] >= 0
    assert state.agents.n >= pop_before

    # 5. Erase culture
    state, rc6 = ad.apply_intervention(state, spec, "erase_culture", {})
    assert rc6["skills_cleared"] >= 0
    assert all(len(sl) == 0 for sl in state.agents.skills)

    # 6. Destroy ruins (stage a ruin with conserved mass first)
    take_a = min(0.5, float(state.eco.material_a[0, 0]))
    take_b = min(0.5, float(state.eco.material_b[0, 0]))
    state.eco.material_a[0, 0] -= take_a
    state.eco.material_b[0, 0] -= take_b
    state.ruins.append(
        Ruin(
            ruin_id=999,
            original_kind="library",
            x=1.0,
            y=1.0,
            collapsed_tick=state.tick,
            age_ticks=0,
            max_lifetime=1000,
            era_built=1,
            mass_a=take_a,
            mass_b=take_b,
            inscribed_skills=[],
        )
    )
    state, rc7 = ad.apply_intervention(state, spec, "destroy_ruins", {})
    assert rc7["ruins_destroyed"] >= 1
    assert len(state.ruins) == 0

    for _ in range(15):
        state = ad.step(state, spec)

    m = ad.metrics(state, spec)
    assert m["resource_ledger_residual"] < 1e-8


def test_structure_collapse_to_ruin_and_archaeological_rediscovery() -> None:
    """Verify abandoned library -> Ruin -> post-collapse excavation -> lost skill rediscovery."""
    spec = _preset("civilization_world_endless")
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)

    # Register an ancient high-efficiency skill (never held by living citizens after erasure)
    ancient_proc = SkillProcedure(
        skill_id=state.next_skill_id,
        parent_skill_id=-1,
        secondary_parent_id=-1,
        revision=3,
        inventor_id=999999,
        origin_tick=0,
        depth=3,
        target_resource=3,
        ops=("locate", "process_a", "process_b", "combine", "extract"),
        phase=0.25,
        efficiency=3.1,
        root_efficiency=1.2,
    )
    state.registry.register(ancient_proc)
    state.next_skill_id += 1

    # Stage an old neglected library with conserved material mass from cell (5, 5)
    take_a = min(0.5, float(state.eco.material_a[5, 5]))
    take_b = min(0.5, float(state.eco.material_b[5, 5]))
    state.eco.material_a[5, 5] -= take_a
    state.eco.material_b[5, 5] -= take_b

    lib_x, lib_y = 5.5, 5.5
    state.structures.append(
        Structure(
            struct_id=state.next_struct_id,
            kind="library",
            x=lib_x,
            y=lib_y,
            built_tick=0,
            last_used_tick=-10_000,  # forces immediate idle collapse on next step
            builder_id=999999,
            era_built=1,
            mass_a=take_a,
            mass_b=take_b,
            inscribed_skills=[ancient_proc.skill_id],
        )
    )
    state.next_struct_id += 1

    # Move all agents far away for 1 tick so the library collapses without being maintained
    state.agents.x[:] = 25.0
    state.agents.y[:] = 25.0
    state = ad.step(state, spec)

    assert len(state.ruins) >= 1
    ruin = state.ruins[-1]
    assert ancient_proc.skill_id in ruin.inscribed_skills
    assert any(ev.kind == "ruin_formed" for ev in state.chronicle)

    # Erase living culture and gather citizens around the ancient ruin to excavate
    state, _ = ad.apply_intervention(state, spec, "erase_culture", {})
    state.agents.x[:] = ruin.x
    state.agents.y[:] = ruin.y
    state.agents.energy[:] = 8.0

    for _ in range(40):
        state = ad.step(state, spec)
        if state.ruin_rediscoveries >= 1:
            break

    assert state.ruin_excavations >= 1
    assert state.ruin_rediscoveries >= 1
    assert any(ev.kind == "ruin_rediscovered" for ev in state.chronicle)
    assert ad.metrics(state, spec)["resource_ledger_residual"] < 1e-8


def test_extinction_reseeding_and_bounded_memory() -> None:
    """Verify post-extinction migrant reseeding advances Era and long runs bound memory."""
    spec = _preset("civilization_world_endless")
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)

    # Simulate total extinction cleanly (returning agent inventory to soil for conservation)
    for k in range(state.agents.n):
        ix = (
            int(
                np.floor(
                    state.agents.x[k]
                    / spec.experiment.world.width
                    * spec.experiment.world.resolution
                )
            )
            % spec.experiment.world.resolution
        )
        iy = (
            int(
                np.floor(
                    state.agents.y[k]
                    / spec.experiment.world.height
                    * spec.experiment.world.resolution
                )
            )
            % spec.experiment.world.resolution
        )
        state.eco.material_a[iy, ix] += float(state.agents.inv_a[k])
        state.eco.material_b[iy, ix] += float(state.agents.inv_b[k])
    state.agents = state.agents.take(np.array([], dtype=np.int64))
    assert state.agents.n == 0

    wait = spec.experiment.dynamics.ecology.reseed_wait_ticks
    for _ in range(wait + 5):
        state = ad.step(state, spec)

    assert state.era == 2
    assert state.agents.n > 0
    assert ad.metrics(state, spec)["resource_ledger_residual"] < 1e-8

    # Run 600 more ticks across compaction boundaries and verify bounded chronicle & registry
    for _ in range(600):
        state = ad.step(state, spec)

    assert len(state.chronicle) <= MAX_CHRONICLE
    assert len(state.registry.procedures) < 1000
    assert ad.metrics(state, spec)["resource_ledger_residual"] < 1e-7
