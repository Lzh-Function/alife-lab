# ADR 0057: Endless Runtime Mode (`max_steps = 0`) and `civilization_world` Slice 1

- **Status:** Accepted (2026-11-29)
- **Context:** Users want an unprecedented, open-ended civilization simulation capable of running indefinitely (hours to days without hitting artificial `max_steps`, wall-time, disk, or RAM ceilings), featuring physical terrain, dynamic climate epochs, emergent roads, shared infrastructure (granaries, workshops, libraries), post-collapse ruins with archaeological technology rediscovery, and an automatic macro-history chronicle—while preserving exact resource conservation, strict 3-layer separation, determinism, negative controls, and full browser operability. Additionally, localizing default run titles to Japanese revealed that `core.spec._NAME` rejected non-ASCII characters.

## Decisions

1. **Unicode-safe run naming (`core.spec._NAME`):**
   - Relax `_NAME` from ASCII-only `^[A-Za-z0-9_.\- ]+$` to `^[^\x00-\x1f\x7f/\\]+$` (1..120 chars, disallowing control characters and path separators). Existing ASCII preset names keep identical `spec_hash`es.
2. **Endless execution mode (`RunnerSpec.max_steps = 0`):**
   - Allow `max_steps >= 0` in `RunnerSpec`; `0` denotes an unbounded run that only stops on user pause/cancel, disk limit, or wall-time limit.
   - Allow `ExecutionProfile.limits.max_walltime_seconds >= 0` (`0` = unlimited walltime) and add `checkpoint_retention: int = 0` (`0` = keep all; `> 0` = keep initial, manual, milestone, shutdown/final, and at most the latest `N` periodic checkpoints on disk, atomically removing superseded periodic `.npz` files).
   - Provide `configs/execution_profiles/local_endless.yaml` (`max_walltime_seconds: 0`, `max_disk_mb: 8192`, `checkpoint_retention: 12`, CPU-safe `backend: auto`).
3. **New independent substrate `civilization_world` (`mode: "exploratory"`):**
   - Keeps `cultural_world` and all 25 existing substrates 100% untouched and hash-identical.
   - Six independent `SeedSequence`-derived RNG streams (`env`, `birth`, `policy`, `learn`, `transmit`, `tech`) saved verbatim in checkpoints for exact deterministic replay and shared-environment paired controls.
   - Exact per-resource conservation across terrain fields, agent inventories, active structures, ruins, consumption, and decay (`max_ledger_residual <= 1e-9`).
   - Physical terrain (`elevation`), dynamic multi-frequency climate epochs (`abundance`, `temperate`, `drought`, `ice_age`, `mineral_surge`), emergent `road` traversal fields, conserved-mass structures (`granary`, `workshop`, `library`), post-collapse `Ruin` objects retaining ancient DSL tablets for archaeological excavation (`ruin_rediscovery`), optional post-extinction migrant reseeding (`Era + 1`), bounded memory compaction, and an automatic `WorldChronicle`.
   - Live tick-boundary causal interventions (`trigger_climate_shift`, `destroy_ruins`, `erase_culture`, `forbid_exchange`, `seed_migrants`, `add_resource`) and paired negative-control presets (`civilization_world_no_ruins`, `civilization_world_no_roads`, `civilization_world_stationary_climate`, `civilization_world_no_culture`).
   - GUI-first end-to-end support (`Catalog.tsx` endless toggle + `CivilizationPanel.tsx` chronicle/structures/ruins/climate dashboard) adhering strictly to `AGENTS.md` Boundary #12 (zero design-doc codes or raw developer identifiers in user-facing copy).

## Consequences

- Any substrate can now run in endless mode (`max_steps = 0`) without exhausting disk space when using `local_endless`.
- `civilization_world` runs comfortably on CPU-only hardware at interactive speed while staying bounded in RAM and checkpoint size over tens of thousands of ticks.
- Clean plugin seam in `civilization_world` controllers and agents prepares directly for Slice 2 (connectome-seeded neural brains) and Slice 3 (emergent polities & social norms).
