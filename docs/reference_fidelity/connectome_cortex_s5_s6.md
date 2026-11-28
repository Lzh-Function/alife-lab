# Stage 6 Reference Fidelity & Empirical Report: S5 Mouse MICrONS, S6 Human H01, and S7 Status

- **Date:** 2026-11-28
- **ADR:** [ADR 0056](../decisions/0056-stage6-cortical-connectomes-s5-s6.md)
- **Implementation:** [`cortex_packs.py`](../../src/alife_lab/connectome/cortex_packs.py), [`cortex_assays.py`](../../src/alife_lab/connectome/cortex_assays.py), [`registry.py`](../../src/alife_lab/connectome/registry.py), [`cli.py`](../../src/alife_lab/cli.py), [`research_tools.py`](../../src/alife_lab/service/research_tools.py), [`ResearchHub.tsx`](../../frontend/src/components/ResearchHub.tsx)
- **Evidence Levels:**
  - `microns_mm3` (S5) structural checks & 2P-EM functional matching: **E2**; Like-to-Like 4-arm paired comparison: **E3** (reference vs official distance-dependent control vs degree/sign-shuffled control vs permuted-tuning control).
  - `h01_cortex` (S6): **E2** soma/layer census & shard-extracted intra-slab edges, paired with `mode="exploratory"` and `H01_FRAGMENT_FRAMING_NOTE` (severed 0.17 mm slab fragment, no paired functional recordings).
  - `Fish1` (S7): documented deferral (`ZEBRAFISH_S7_STATUS_NOTE`, CAVE interactive Google auth required).

---

## 1. Empirical Dataset Provenance, Disk Budget, and Security

All raw and derived empirical files remain outside Git under `.alife/datasets/` (`ALIFE_MAX_DATASETS_MB = 12288` / 12 GB default) with zero pickles (PyTables attributes bypassed; `allow_pickle=False` on `.npy`):

| Dataset | Source & Files | Size | Verification / Extraction |
|---|---|---:|---|
| `microns_mm3` (S5) | Zenodo `10.5281/zenodo.16744240` (`microns_mm3_connectome_v1412.h5`, `microns_mm3_v1412_distance_dependent_control.h5`), BossDB `cell_types/` (3 CSV), BossDB `digital_twin_properties/v2/` (6 CSV/NPY), `func_unit_em_match_release.csv` (12 files total) | 1,116.18 MB raw (`4.2 GB` total `.alife/datasets` across S1–S6) | SHA-256 verified (`verify_dataset` PASS); **50,948** neurons (`45,598 EXC` / `5,350 INH`), **7,463,640** directed edges, **11,554,859** synapses, **0** self-loops |
| `h01_cortex` (S6) | Official GCS `gs://h01-release` `data/20210601/c3/tables/somas.csv` (`cc38c8670bbeb3d6…`) + `data/20210729/c3/synapses/precomputed/{pre,post}_synaptic_cell/{0..f}.shard` | 6.26 MB raw + 132.9 KB derived Parquet (`567.3 MB` streamed vs `126.07 GB` uncompressed JSON) | SHA-256 verified; **49,379** somas (**16,087** neurons = 8,803 pyramidal, 4,688 IN, 1,535 spiny atypical, 193 spiny stellate, 868 unclassified neuron); **30,613** directed neuron-to-neuron edges (**41,981** synapses, `parquet_sha256: 800ac45267609cc6…`) extracted in `180.33 s` |

---

## 2. S5 MICrONS Functional Connectivity (`microns-like-to-like`)

- **2P-to-EM Co-registration:** 158 exact supervoxel anchors + global 3D 2P→EM affine + per-scan median translation refinement (median CV residual **`8.803 µm`**, match radius `<= 10.0 µm`) matched **`18,103`** unique EM neurons (`16,101` valid with `cc_abs >= 0.2`, `13,340` orientation-tuned with `OSI >= 0.2`).
- Measured on empirical `microns_mm3` (`seed=1`, E→E edges filtered cleanly because Zenodo `v1412_distance_dependent_control.h5` covers the 45,598 excitatory neurons with 100% `pt_supervoxel_id` match; wall `5.062 s`):

| Arm | Matched E→E Edges | Synapses | Feature Cosine (±SEM) | Weighted Cosine | Ori Diff° (±SEM) | Like-to-Like Enrichment (`<22.5° / >67.5°`) |
|---|---:|---:|---:|---:|---:|---:|
| **`reference` (MICrONS v1412)** | 467,020 | 531,532 | **0.069677 ± 0.000160** | **0.070415** | **42.33° ± 0.049°** | **1.263×** (0.3222 / 0.2552) |
| `distance_dependent_control` | 473,401 | 473,401 | 0.059994 ± 0.000156 | 0.059994 | 43.13° ± 0.048° | 1.180× (0.3110 / 0.2635) |
| `shuffled_control` | 482,970 | 569,381 | 0.035669 ± 0.000143 | 0.035720 | 43.54° ± 0.048° | 1.135× (0.3042 / 0.2680) |
| `permuted_tuning_control` | 467,020 | 531,532 | 0.034209 ± 0.000144 | 0.034347 | 43.98° ± 0.050° | 1.090× (0.2996 / 0.2748) |

All 5 validation checks pass (`all_checks_passed: true`, evidence level **E3**), and cosine enrichment decays monotonically with 3D soma separation (`0.07935` at `0–150 µm` → `0.05911` at `150–350 µm` → `0.04554` at `>350 µm`).

---

## 3. S5 MICrONS Held-Out Prediction & RTX 5070 LIF Tuning (`microns-visual-fit`)

### 3.1 Held-Out 20% Feature Vector Prediction (`>= 2` training presynaptic partners)

| Arm | Evaluated Neurons | Held-Out Cosine Sim (±SEM) |
|---|---:|---:|
| **`reference` (MICrONS v1412)** | 2,947 | **0.211483 ± 0.002149** |
| `distance_dependent_control` | 2,963 | 0.201922 ± 0.001980 |
| `shuffled_control` | 2,958 | 0.119309 ± 0.001834 |
| `permuted_tuning_control` | 2,947 | 0.119038 ± 0.001849 |

### 3.2 L4 Orientation Wave → L2/3 + L5 LIF Selectivity & RTX 5070 GPU Benchmark

Measured across 4 orientations `(0°, 45°, 90°, 135°)` × `80 ms` ticks across 50,948 neurons (`w_syn_mv = 0.60`, default calibrated so sparse E/I-balanced firing crosses `> 0.05 Hz` while preserving sharp orientation tuning):

| Arm | Backend (`w_syn_mv=0.60`) | Target Pop Hz | Aligned Hz | Orthogonal Hz | Tuning Selectivity (`OSI_eff`) | Wall Time | Peak CuPy VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **`reference`** | **RTX 5070 `cupy`** (vs CPU `numpy`) | 0.0966 | **0.1545** | 0.0931 | **0.2479** | **0.332 s** GPU (cold JIT) / 1.057 s CPU | **62.15 MiB** |
| `distance_dependent_control` | **RTX 5070 `cupy`** (vs CPU `numpy`) | 0.8353 | 1.1020 | 1.1523 | −0.0223 | **0.043 s** GPU | **62.15 MiB** |
| `shuffled_control` | **RTX 5070 `cupy`** (vs CPU `numpy`) | 0.2974 | 0.3094 | 0.3012 | 0.0135 | **0.046 s** GPU (vs 1.025 s CPU: **22.3×**) | **62.15 MiB** |

- **Scientific fidelity observation:** At `w_syn_mv = 0.45`, the reference MICrONS circuit achieved slightly higher tuning selectivity (`0.2584` vs `0.0470` shuffled) due to **5,350 inhibitory interneurons** sharpening aligned L2/3 + L5 responses (`0.0715 Hz` aligned vs `0.0421 Hz` orthogonal), with `target_pop_hz = 0.0469 Hz` just below the `0.05 Hz` active-rate floor; raising the empirical default to `0.60 mV` (`target_pop_hz = 0.0966 Hz`) keeps CuPy/NumPy agreement exact to 4 decimal places (`all_checks_passed: true`) while delivering **~22×–23.8×** LIF acceleration once CUDA kernels are compiled.

---

## 4. Seven-Species Comparison & S6 H01 Cut-Fragment Analysis

Measured on local empirical packs (`alife connectome compare-species ... --no-physiology --json`, `wall = 2.079 s`; cortical laminar comparison `cortex-compare`, `wall = 3.147 s`):

| Dataset | Stage | Neurons / Cells | Directed Edges | Synapses | Mean Out-Deg | Exc Neuron Share (Cortical) | Reciprocity | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ciona_larva` | S4 | 205 | 2,903 | 13,295 | 14.16 | — | 0.2091 | Whole chordate larva CNS |
| `celegans_302` | S1 | 302 | 5,764 | 29,114 | 19.09 | — | 0.6728 | `graded` + `37.47%` gap junctions |
| `platynereis_3d` | S3 | 1,720 | 8,451 | 19,991 | 4.91 | — | 0.1580 | Whole-body annelid matrix |
| `fly_larva_l1` | S2 | 2,956 | 110,677 | 352,611 | 37.44 | — | 0.2606 | L1 whole brain + mushroom body |
| **`h01_cortex`** | **S6** | **16,087** | **30,613** | **41,981** | **1.90** | **70.73%** (`29.27% INH`) | **0.0141** | **1 mm³ slab (~0.17 mm thick); 60.6% intra-slab E→E within L2/3** |
| **`microns_mm3`** | **S5** | **50,948** | **7,463,640** | **11,554,859** | **146.50** | **89.50%** (`10.50% INH`) | **0.0766** | **V1 volume; intact L4→L2/3/L5/L6 columnar wiring (`3,520,324` laminar E→E syn)** |
| `flywire_783` | F0 | 138,639 | 15,091,983 | 54,492,922 | 108.86 | — | 0.2660 | Whole adult female fly brain |

- **Honest Cortical Slab Observation:** While `h01_cortex` reproduces the landmark Shapson-Coe et al. (2024) finding of nearly **3× higher interneuron proportion** in human cortex (`29.27%` vs `10.50%` in MICrONS mouse V1), scanning all 15,778 soma-linked C3 segments against the H01 precomputed shards shows `26,222,718` postsynaptic sites onto those somas versus only `152,628` traced presynaptic sites originating from inside-slab somas (`30,613` matched soma-to-soma edges, `mean_out_degree = 1.903`), because distal axons enter/exit the `~0.17 mm` slab boundaries. Consequently, `h01_l4_exc -> h01_l5_pyramidal` probe output is `0.0 Hz` at `w_syn_mv = 0.65` (`pop = 24.45 Hz` locally inside L4), providing an honest quantitative justification for keeping H01 restricted to `mode="exploratory"`.
