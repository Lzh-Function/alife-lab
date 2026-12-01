# ADR 0058: Connectome-Seeded Neural Brain × Civilization Hybrid (`civilization_world` Slice 2)

- **Status:** Accepted (2026-12-01)
- **Context:** In Slice 1 (ADR 0057), `civilization_world` citizens were controlled by a vectorized feedforward MLP (`controller.kind = "mlp"`). To unite ALife Lab's connectome biology track with infinite-horizon cultural civilization dynamics without sacrificing CPU-only viability or 100+ tick/s throughput, citizens need a biologically grounded recurrent neural controller derived from real offline connectome motifs, paired with a degree-preserving shuffled-wiring negative control and a live mid-run causal wiring intervention.
- **Decision:**
  1. Add `src/alife_lab/substrates/civilization_world/brain.py` implementing a deterministic recurrent connectome microcircuit controller (`H = 16` canonical named neurons per citizen) supporting two offline species motifs built directly from ALife Lab's canonical connectome packs:
     - `drosophila_mb`: 16-neuron Mushroom Body + descending premotor motif anchored on `make_synthetic_mb_pack()` (Kenyon cells `KC`, inhibitory `APL`, approach `MBON11`, avoidance `MBON01`, reward `PAM01`, punishment `PPL101`, descending premotor neurons `DN_L/F/R`) preserving Dale's law excitatory/inhibitory signs and feedforward disinhibition.
     - `celegans_command`: 16-neuron chemotaxis + locomotion command circuit extracted from `make_synthetic_celegans_302_pack()` (`ASE`, `AWC`, `ASH`, `AIY`, `AIB`, `AVB`, `AVA`, `SMD` bilateral pairs) preserving both chemical synapses and symmetric bidirectional ohmic gap junctions.
  2. Implement `controller.kind = "connectome_shuffled"` using `alife_lab.connectome.lif.make_shuffled_csr` on the motif's chemical graph (and symmetric degree-preserving edge shuffle on gap junctions) to preserve out-degree, weight multiset, and Dale sign distribution while destroying biological circuit topology.
  3. Preserve strict 3-layer separation:
     - **Genotype (heritable):** sensory-to-neuron projection `w1`, neuron bias `b1`, neuron-to-action readout `w2`, `b2`, `gene_lr`, `gene_social`.
     - **Lifetime (non-heritable):** recurrent neural membrane potential `brain_v (n, H)` (reset to 0 at birth), lifetime readout plasticity `dw2`, reward baseline `rbase`, energy, inventory.
     - **Culture:** explicit skill slots, structures, ruins.
  4. Add tick-boundary causal intervention `shuffle_wiring` (toggle between intact biological motif and degree-preserving shuffled wiring mid-run, logged in `World Chronicle`) and passive neural telemetry (`brain_mean_activity`, `brain_synchrony`, `brain_plasticity_norm`) plus per-neuron activity inspection.
  5. Keep `controller.kind = "mlp"` and all Slice 1 presets bit-for-bit unchanged (omitting optional `connectome_source` from canonical JSON when `None`).
- **Consequences:**
  - Enables direct paired comparisons (`drosophila_mb` vs `celegans_command` vs `connectome_shuffled` vs `mlp`) under identical ecological RNG streams and exact mass conservation (`resource_ledger_residual <= 1e-8`).
  - Vectorized `(n, 16) @ (16, 16)` recurrent integration adds <0.1 ms/tick on pure CPU, preserving endless-horizon interactive performance.
  - Known limitation: compact 16-neuron functional motifs capture canonical microcircuit topology (disinhibition, command reversal, gap junctions) rather than full 139k-cell whole-brain biophysical firing; full-brain offline replay remains in `connectome` / `fly_world`.
