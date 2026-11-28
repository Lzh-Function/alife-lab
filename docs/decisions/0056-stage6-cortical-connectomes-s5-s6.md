# ADR 0056: Stage 6 Cortical Connectomes (S5 Mouse MICrONS & S6 Human H01)

- **Status:** Accepted (2026-11-28)
- **Context:** Completing Stage 6 of the unified roadmap ([`cultural_world_plan.md`](../plans/cultural_world_plan.md)) integrates large mammalian cortical connectomes into ALife Lab while keeping zero-pickle security, `ALIFE_MAX_DATASETS_MB` disk discipline, RTX 5070 VRAM bounds, and CPU CI compatibility intact. Prior estimates assumed full raw MICrONS + H01 archives (~100+ GB) might exceed the local 12 GB dataset cap or RTX 5070 12 GB VRAM.

## Decisions

### 1. Zero-Pickle Empirical Packaging & Disk Budget (`12288 MB`)
- **[`registry.py`](../../src/alife_lab/connectome/registry.py)** raises default `max_datasets_mb` (`settings.py` & `fetch_dataset`) from `4096` to `12288` (12 GB), registers `.h5` and `.npy` in `ALLOWED_SUFFIXES` (preserving `.pkl` in `FORBIDDEN_SUFFIXES`), and pins SHA-256 checksums for:
  - **S5 `microns_mm3` (1,116.18 MB / 12 files):** Zenodo `10.5281/zenodo.16744240` condensed v1412 connectome (`50,948` neurons, `7,463,640` edges, `11,554,859` synapses) + Zenodo v1412 `distance_dependent_control.h5` (`45,598` excitatory neurons, `3,037,433` E→E synapses) + BossDB `cell_types/` (3 CSV) + BossDB `digital_twin_properties/v2/` (6 CSV/NPY) + EM-2P anchor matches (`func_unit_em_match_release.csv`). PyTables `.attrs['info']` Python-2 pickle opcodes are bypassed completely by reading raw HDF5 datasets only; numpy `.npy` files load with `allow_pickle=False`.
  - **S6 `h01_cortex` (6.26 MB raw + streaming shard join):** Official GCS `gs://h01-release` `data/20210601/c3/tables/somas.csv` (`49,379` somas, `16,087` neurons across Layers 1–6 and white matter) plus direct HTTPS Range queries on Neuroglancer precomputed uint64 shard indexes (`data/20210729/c3/synapses/precomputed/{pre,post}_synaptic_cell/{0..f}.shard`, downloading `567.3 MB` over wire vs `126.07 GB` uncompressed JSON) to materialize `.alife/datasets/h01_cortex/derived/h01_neuron_edges.parquet` (`30,613` directed edges / `41,981` matched neuron-to-neuron synapses).

### 2. Coregistration, Scientific Guardrails, and S7 Deferral
- **2P-to-EM Co-registration ([`cortex_packs.py`](../../src/alife_lab/connectome/cortex_packs.py)):** 158 exact supervoxel anchors fit a global 3D 2P→EM affine + per-scan median translation refinement (median CV residual `8.803 µm`), matching `18,103` unique EM neurons within `10.0 µm` to digital-twin functional readout weights (`readout_weights.npy`), OSI/pref_ori, and `cc_abs`.
- **H01 Fragment Framing Guardrail ([`spec.py`](../../src/alife_lab/core/spec.py)):** `h01_cortex` and `synthetic_h01_cortex` enforce `mode="exploratory"` and attach `H01_FRAGMENT_FRAMING_NOTE` explaining severed slab boundaries (`~0.17 mm` thick `~1 mm^3` sample) and absence of paired functional recordings.
- **S7 Zebrafish (`Fish1`):** Documented explicitly (`ZEBRAFISH_S7_STATUS_NOTE`) as publicly announced (`fish1-release.storage.googleapis.com`, 7 dpf, 187,053 somas, ~30M synapses) but deferred pending interactive Google-authenticated CAVE tokens for bulk queries.

### 3. Cortical Assays & Full GUI–CUI Parity
- **[`cortex_assays.py`](../../src/alife_lab/connectome/cortex_assays.py)** adds 3 comparative assays (`run_microns_like_to_like_assay`, `run_microns_visual_fit_assay` supporting NumPy CPU & RTX 5070 CuPy, `run_cortex_mouse_vs_human_assay`).
- **[`cli.py`](../../src/alife_lab/cli.py)**, **[`research_tools.py`](../../src/alife_lab/service/research_tools.py)** (`RESEARCH_TOOLS`: `23 -> 27`), **[`ResearchHub.tsx`](../../frontend/src/components/ResearchHub.tsx)** (dedicated `MicronsLikeToLikeView`, `MicronsVisualFitView`, `CortexCompareView`), presets/scenarios (`configs/{presets,scenarios}/connectome_{microns_mm3,h01_cortex}*`), and JA/EN i18n deliver complete browser parity plus deterministic offline synthetic counterparts (`synthetic_microns_v1`, `synthetic_h01_cortex`) for CPU CI.

## Consequences

- **Positive:** Empirical S5 & S6 connectomes plus 7-species cross-species comparison run interactively in the browser and CLI while keeping total dataset footprint around ~4.3 GB (`<= 12 GB` budget) and RTX 5070 CuPy peak LIF pool VRAM at only `62.15 MiB`.
- **Reversibility:** All Stage 6 code lives in additive modules (`cortex_packs.py`, `cortex_assays.py`) and additive presets/views; zero existing dataset specs, hashes, or Stage 1–5 substrates were altered.
