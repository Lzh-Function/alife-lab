"""Unit, conservation, determinism, rediscovery, and endurance tests for civilization_world."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alife_lab.core.spec import ExperimentSpec
from alife_lab.service.catalog import load_presets
from alife_lab.substrates import get_adapter
from alife_lab.substrates.civilization_world.agents import make_offspring
from alife_lab.substrates.civilization_world.brain import build_connectome_motif
from alife_lab.substrates.civilization_world.structures import MAX_CHRONICLE, Ruin, Structure
from alife_lab.substrates.cultural_world.memory import SkillProcedure

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _preset(pid: str) -> ExperimentSpec:
    presets = load_presets(CONFIGS_DIR)
    assert pid in presets, f"missing preset {pid}"
    return presets[pid].spec


def _assert_valid_civ_v1_frame(header: dict[str, Any], raw: bytes, expected_pop: int) -> None:
    assert header["codec"] == "civ_v1"
    w = int(header["width"])
    h = int(header["height"])
    layers = int(header["grid_layers"])
    stride = int(header["agent_stride"])
    n_ag = int(header["num_agents"])
    assert layers == 5
    assert stride == 9
    assert n_ag == expected_pop
    assert header["population"] == expected_pop
    grid_len = layers * w * h
    pad_len = (4 - (grid_len % 4)) % 4
    agent_offset = grid_len + pad_len
    assert agent_offset % 4 == 0
    assert len(raw) == agent_offset + n_ag * stride * 4
    assert isinstance(header["structures"], list)
    assert isinstance(header["ruins"], list)
    assert isinstance(header["polities"], list)
    assert isinstance(header["fx"], list)
    assert isinstance(header["recent_chronicle"], list)
    if n_ag > 0:
        ag = np.frombuffer(raw, dtype="<f4", offset=agent_offset).reshape((n_ag, stride))
        assert np.all(np.isfinite(ag))
        assert np.all((ag[:, 4] >= 0.0) & (ag[:, 4] <= 3.0))
        assert np.all((ag[:, 8] >= 0.0) & (ag[:, 8] <= 1.0))


@pytest.mark.parametrize(
    "preset_id",
    [
        "civilization_world_endless",
        "civilization_world_no_ruins",
        "civilization_world_no_roads",
        "civilization_world_stationary_climate",
        "civilization_world_no_culture",
        "civilization_world_connectome_fly",
        "civilization_world_connectome_worm",
        "civilization_world_connectome_shuffled",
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
    _assert_valid_civ_v1_frame(header, raw, int(m["population"]))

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
    elif preset_id in ("civilization_world_connectome_fly", "civilization_world_connectome_worm"):
        assert m["brain_wiring_intact"] == 1.0
        assert m["brain_mean_activity"] > 0.0
    elif preset_id == "civilization_world_connectome_shuffled":
        assert m["brain_wiring_intact"] == 0.0
        assert m["brain_mean_activity"] > 0.0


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


def test_connectome_motif_topology_and_degree_preserving_shuffle() -> None:
    """Verify biological motifs preserve canonical edges/symmetry and shuffle alters topology."""
    fly_intact = build_connectome_motif("drosophila_mb", shuffled=False, seed=42)
    fly_shuf = build_connectome_motif("drosophila_mb", shuffled=True, seed=42)
    assert len(fly_intact.neuron_names) == 16
    assert fly_intact.chem_edge_count >= 30
    # Canonical MBON11 (idx 9) inhibits MBON01 (idx 10)
    assert fly_intact.w_chem[9, 10] < 0.0
    assert not np.array_equal(fly_intact.w_chem, fly_shuf.w_chem)

    worm_intact = build_connectome_motif("celegans_command", shuffled=False, seed=42)
    worm_shuf = build_connectome_motif("celegans_command", shuffled=True, seed=42)
    assert worm_intact.chem_edge_count >= 20
    assert worm_intact.gap_edge_count >= 10
    assert np.allclose(worm_intact.g_gap, worm_intact.g_gap.T)
    assert np.allclose(worm_shuf.g_gap, worm_shuf.g_gap.T)
    assert worm_intact.gap_edge_count == worm_shuf.gap_edge_count
    assert np.isclose(worm_intact.g_gap.sum(), worm_shuf.g_gap.sum())
    assert not np.array_equal(worm_intact.w_chem, worm_shuf.w_chem)


def test_connectome_brain_strict_3layer_separation_and_determinism() -> None:
    """Verify non-heritable brain_v resets at birth and checkpoint round-trip is bit-exact."""
    spec = _preset("civilization_world_connectome_worm")
    ad = get_adapter("civilization_world")
    st_a = ad.initialize(spec)
    for _ in range(50):
        st_a = ad.step(st_a, spec)
    assert np.any(np.abs(st_a.agents.brain_v) > 1e-4)

    # Offspring must NEVER inherit parent's lifetime brain_v, dw2, or cultural skills
    children = make_offspring(
        st_a.agents,
        np.array([0, 1], dtype=np.int64),
        spec.experiment,  # type: ignore[arg-type]
        tick=st_a.tick,
        start_id=st_a.next_id,
        rng_birth=np.random.default_rng(7),
    )
    assert np.all(children.brain_v == 0.0)
    assert np.all(children.dw2 == 0.0)
    assert all(len(s) == 0 for s in children.skills)

    # Bit-exact checkpoint round-trip including recurrent brain_v and wiring_override
    st_a, _ = ad.apply_intervention(st_a, spec, "shuffle_wiring", {"shuffled": True})
    payload = ad.serialize_state(st_a)
    st_b = ad.deserialize_state(payload, spec)
    assert ad.state_distance(st_a, st_b)["exact_equal"] is True
    for _ in range(40):
        st_a = ad.step(st_a, spec)
        st_b = ad.step(st_b, spec)
    assert ad.state_distance(st_a, st_b)["exact_equal"] is True


def test_shuffle_wiring_intervention_and_mlp_rejection() -> None:
    """Verify live shuffle_wiring toggles motif, logs chronicle, preserves mass, rejects MLP."""
    spec_fly = _preset("civilization_world_connectome_fly")
    ad = get_adapter("civilization_world")
    st = ad.initialize(spec_fly)
    for _ in range(30):
        st = ad.step(st, spec_fly)
    assert ad.metrics(st, spec_fly)["brain_wiring_intact"] == 1.0

    st, rc1 = ad.apply_intervention(st, spec_fly, "shuffle_wiring", {"shuffled": True})
    assert rc1["shuffled"] is True
    st = ad.step(st, spec_fly)
    assert ad.metrics(st, spec_fly)["brain_wiring_intact"] == 0.0
    assert any(ev.kind == "wiring_shifted" for ev in st.chronicle)

    st, rc2 = ad.apply_intervention(st, spec_fly, "shuffle_wiring", {"shuffled": False})
    assert rc2["shuffled"] is False
    st = ad.step(st, spec_fly)
    assert ad.metrics(st, spec_fly)["brain_wiring_intact"] == 1.0
    assert ad.metrics(st, spec_fly)["resource_ledger_residual"] < 1e-8

    # MLP controller must reject shuffle_wiring cleanly
    spec_mlp = _preset("civilization_world_endless")
    st_mlp = ad.initialize(spec_mlp)
    with pytest.raises(ValueError, match="connectome"):
        ad.apply_intervention(st_mlp, spec_mlp, "shuffle_wiring", {"shuffled": True})


@pytest.mark.parametrize(
    "preset_id",
    [
        "civilization_world_polities",
        "civilization_world_no_norms",
        "civilization_world_random_symbols",
    ],
)
def test_polities_presets_conservation_render_and_negative_controls(preset_id: str) -> None:
    """Verify Slice 3 presets run 220 ticks with exact conservation, valid RGB, and controls."""
    spec = _preset(preset_id)
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)

    for _ in range(220):
        state = ad.step(state, spec)

    m = ad.metrics(state, spec)
    assert m["resource_ledger_residual"] < 1e-8
    assert m["population"] > 0

    header, raw = ad.render(state)
    _assert_valid_civ_v1_frame(header, raw, int(m["population"]))

    if preset_id == "civilization_world_polities":
        assert m["polity_count"] >= 1.0
        assert m["largest_polity_share"] > 0.0
        assert m["cultural_polarization"] > 0.0
        assert (
            m["altruistic_transfers"] > 0.0
            or m["sanction_events"] > 0.0
            or float(np.std(state.agents.norms)) > 0.02
        )
    elif preset_id == "civilization_world_no_norms":
        assert m["altruistic_transfers"] == 0.0
        assert m["sanction_events"] == 0.0
        assert np.all(state.agents.norms == 0.5)
        assert m["norm_generosity_mean"] == 0.5
        assert m["norm_civic_mean"] == 0.5
        assert m["norm_trust_mean"] == 0.5
        assert m["norm_sanction_mean"] == 0.5
        assert m["polity_count"] >= 1.0
        assert m["cultural_polarization"] > 0.0
    elif preset_id == "civilization_world_random_symbols":
        assert m["cultural_polarization"] == 0.0
        assert np.allclose(state.agents.symbol_vec, 0.5)
        assert float(np.std(state.agents.norms)) > 0.02


def test_polities_strict_3layer_separation_and_bit_exact_checkpoint() -> None:
    """Verify offspring never inherit norms/polity/emblem and checkpoint round-trip is bit-exact."""
    spec = _preset("civilization_world_polities")
    ad = get_adapter("civilization_world")
    st_a = ad.initialize(spec)
    for _ in range(80):
        st_a = ad.step(st_a, spec)

    affiliated = np.flatnonzero(st_a.agents.polity_id >= 0)
    assert affiliated.size >= 2
    parents = affiliated[:2].astype(np.int64)
    assert not np.allclose(st_a.agents.norms[parents], 0.5)
    assert not np.allclose(st_a.agents.symbol_vec[parents], 0.5)

    # Strict 3-layer separation: biological birth resets cultural emblem, norms, polity, and brain
    children = make_offspring(
        st_a.agents,
        parents,
        spec.experiment,  # type: ignore[arg-type]
        tick=st_a.tick,
        start_id=st_a.next_id,
        rng_birth=np.random.default_rng(11),
    )
    assert np.all(children.norms == 0.5)
    assert np.all(children.polity_id == -1)
    assert np.all(children.symbol_vec == 0.5)
    assert np.all(children.dw2 == 0.0)
    assert np.all(children.brain_v == 0.0)
    assert all(len(s) == 0 for s in children.skills)

    # Bit-exact checkpoint round-trip (symbol_vec, norms, polity_id, polities, norms_override)
    st_a, _ = ad.apply_intervention(st_a, spec, "abolish_norms", {"enabled": True})
    assert st_a.norms_override is True
    payload = ad.serialize_state(st_a)
    st_b = ad.deserialize_state(payload, spec)
    assert ad.state_distance(st_a, st_b)["exact_equal"] is True
    assert st_a.norms_override == st_b.norms_override
    assert [p.to_json() for p in st_a.polities] == [p.to_json() for p in st_b.polities]
    assert np.array_equal(st_a.agents.symbol_vec, st_b.agents.symbol_vec)
    assert np.array_equal(st_a.agents.norms, st_b.agents.norms)
    assert np.array_equal(st_a.agents.polity_id, st_b.agents.polity_id)

    for _ in range(40):
        st_a = ad.step(st_a, spec)
        st_b = ad.step(st_b, spec)
    assert ad.state_distance(st_a, st_b)["exact_equal"] is True
    assert [p.to_json() for p in st_a.polities] == [p.to_json() for p in st_b.polities]
    assert ad.metrics(st_a, spec) == ad.metrics(st_b, spec)


def test_polities_interventions_abolish_norms_and_shuffle_symbols() -> None:
    """Verify abolish_norms and shuffle_symbols receipts, chronicle, state, and conservation."""
    spec = _preset("civilization_world_polities")
    ad = get_adapter("civilization_world")
    st = ad.initialize(spec)
    for _ in range(80):
        st = ad.step(st, spec)

    # 1. Abolish norms -> resets all norms to 0.5, freezes transfers/sanctions, logs chronicle
    n_before = st.agents.n
    st, rc_off = ad.apply_intervention(st, spec, "abolish_norms", {"enabled": False})
    assert rc_off == {"norms_enabled": False, "agents_reset": n_before}
    assert st.norms_override is False
    assert np.all(st.agents.norms == 0.5)
    assert all(p.mean_norms == (0.5, 0.5, 0.5, 0.5) for p in st.polities)
    assert any(
        ev.kind == "norms_abolished"
        and ev.detail.get("norms_enabled") is False
        and ev.detail.get("cleared_agents") == n_before
        for ev in st.chronicle
    )

    trans_before = st.altruistic_transfers
    sanc_before = st.sanction_events
    for _ in range(20):
        st = ad.step(st, spec)
    assert st.altruistic_transfers == trans_before
    assert st.sanction_events == sanc_before
    assert np.all(st.agents.norms == 0.5)
    assert ad.metrics(st, spec)["resource_ledger_residual"] < 1e-8

    # Re-enable norms via toggle (empty payload)
    st, rc_on = ad.apply_intervention(st, spec, "abolish_norms", {})
    assert rc_on == {"norms_enabled": True, "agents_reset": 0}
    assert st.norms_override is True
    for _ in range(20):
        st = ad.step(st, spec)
    assert not np.allclose(st.agents.norms, 0.5)

    # 2. Shuffle symbols -> permutes citizen emblems, reclusters, logs chronicle, conserves mass
    sym_before = st.agents.symbol_vec.copy()
    st, rc_shuf = ad.apply_intervention(st, spec, "shuffle_symbols", {})
    assert rc_shuf["agents_shuffled"] == st.agents.n
    assert rc_shuf["polity_count"] == len(st.polities)
    assert not np.array_equal(sym_before, st.agents.symbol_vec)
    assert np.allclose(sym_before.sum(axis=0), st.agents.symbol_vec.sum(axis=0))
    assert any(
        ev.kind == "symbols_shuffled" and ev.detail.get("agents_shuffled") == st.agents.n
        for ev in st.chronicle
    )

    for _ in range(20):
        st = ad.step(st, spec)
    assert ad.metrics(st, spec)["resource_ledger_residual"] < 1e-8


def test_slice1_and_slice2_presets_omit_social_for_stable_spec_hash() -> None:
    """Verify Slice 1 & 2 presets omit dynamics.social so their spec hashes stay unchanged."""
    legacy_presets = (
        "civilization_world_endless",
        "civilization_world_no_ruins",
        "civilization_world_no_roads",
        "civilization_world_stationary_climate",
        "civilization_world_no_culture",
        "civilization_world_connectome_fly",
        "civilization_world_connectome_worm",
        "civilization_world_connectome_shuffled",
    )
    for pid in legacy_presets:
        spec = _preset(pid)
        dyn = spec.experiment.dynamics  # type: ignore[union-attr]
        assert dyn.social is None
        eff = dyn.effective_social()
        assert eff.allow_polities is False
        assert eff.allow_norms is False
        assert eff.allow_symbols is False
        dumped = spec.model_dump(mode="json")
        assert "social" not in dumped["experiment"]["dynamics"]


def test_civ_v1_codec_alignment_fx_and_render_latency() -> None:
    """Verify civ_v1 4-byte alignment, agent stride 9, fx emission, and sub-5ms render latency."""
    spec = _preset("civilization_world_polities")
    ad = get_adapter("civilization_world")
    state = ad.initialize(spec)
    seen_fx_kinds: set[str] = set()
    for _ in range(120):
        state = ad.step(state, spec)
        for ev in state.last_fx:
            seen_fx_kinds.add(str(ev["kind"]))

    header, raw = ad.render(state)
    _assert_valid_civ_v1_frame(header, raw, state.agents.n)
    assert len(header["polities"]) >= 1
    assert seen_fx_kinds & {"trade", "share", "sanction", "build", "birth"}

    # Verify serialized checkpoint preserves identical render output
    payload = ad.serialize_state(state)
    restored = ad.deserialize_state(payload, spec)
    h2, raw2 = ad.render(restored)
    assert h2 == header
    assert raw2 == raw

    # Verify odd grid resolution still maintains 4-byte alignment for float32 agent buffer
    odd_raw = spec.model_dump(mode="python")
    odd_raw["experiment"]["world"]["resolution"] = 17
    odd_spec = ExperimentSpec.model_validate(odd_raw)
    odd_state = ad.initialize(odd_spec)
    odd_hdr, odd_bytes = ad.render(odd_state)
    assert odd_hdr["width"] == 17
    _assert_valid_civ_v1_frame(odd_hdr, odd_bytes, odd_state.agents.n)

    # Verify fast render_frame latency (< 5ms/frame average over 20 renders)
    t0 = time.perf_counter()
    for _ in range(20):
        ad.render(state)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 5.0, f"civ_v1 render_frame too slow: {avg_ms:.2f}ms"
