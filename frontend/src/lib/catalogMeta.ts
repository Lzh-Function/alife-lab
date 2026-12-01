/**
 * User-friendly preset classification, visual subgrouping, and friendly label lookup tables.
 * Keeping this pure metadata in the frontend preserves backend spec hashes and API IDs unchanged.
 */

export type PresetRole = "main" | "quick" | "control";
export type CatalogFilter = "main" | "all" | "quick" | "control";

const CONTROL_PRESETS = new Set<string>([
  "agent_world_fixed",
  "agent_world_no_communication",
  "agent_world_random",
  "agent_world_shuffle",
  "bff_no_execution",
  "boids_no_alignment",
  "civilization_world_connectome_shuffled",
  "civilization_world_no_culture",
  "civilization_world_no_norms",
  "civilization_world_no_roads",
  "civilization_world_no_ruins",
  "civilization_world_random_symbols",
  "civilization_world_stationary_climate",
  "connectome_celegans_302_shuffled",
  "connectome_chimera_worm_fly_mb_shuffled",
  "connectome_ciona_larva_shuffled",
  "connectome_fly_larva_l1_shuffled",
  "connectome_fly_mb_no_dan_control",
  "connectome_fly_shuffled_control",
  "connectome_h01_cortex_shuffled",
  "connectome_microns_mm3_shuffled",
  "connectome_platynereis_3d_shuffled",
  "connectome_sysid_fly_shuffled_control",
  "connectome_task_fly_shuffled_control",
  "creature_quadruped_off",
  "cultural_world_genetic_only",
  "cultural_world_lifetime_only",
  "cultural_world_no_composition",
  "cultural_world_no_exchange_control",
  "cultural_world_no_externalization",
  "cultural_world_vertical_only",
  "flow_lenia_diffusion_control",
  "fly_embodied_banc_vnc_shuffled",
  "fly_embodied_flywire_shuffled",
  "fly_swarm_flywire_no_touch",
  "fly_world_no_signals_control",
  "gray_scott_diffusion_control",
  "lenia_mc_no_cross_channel",
  "lenia_mc_off_niche",
  "lenia_orbium_off_niche",
  "nca_noise_control",
  "nca_untrained_control",
  "particle_life_zero_matrix",
  "pd_nca_frozen",
  "pd_nca_no_competition",
  "physarum_no_deposit",
  "physarum_no_sensing",
  "protocell_fixed_traits",
  "protocell_no_division",
  "protocell_no_membrane",
  "protocell_non_metabolic",
  "protocell_random_partition",
  "reaction_network_cycle_food_only",
  "reaction_network_cycle_no_catalysis",
  "search_asal_lenia_cell_random",
  "search_asal_lenia_mc_cell_random",
  "search_connectome_fly_shuffled_cma",
  "search_connectome_tiny_random",
  "search_creature_coevolve_random",
  "search_lenia_orbium_random",
  "search_lenia_qd_cma",
  "search_lenia_qd_random",
  "worm_embodied_no_gap_control",
  "worm_embodied_shuffled_control",
]);

const QUICK_PRESETS = new Set<string>([
  "agent_world_baseline",
  "bff_reference",
  "boids_flocking",
  "civilization_world_connectome_fly",
  "civilization_world_connectome_worm",
  "civilization_world_endless",
  "civilization_world_polities",
  "connectome_mb_tiny_pavlov",
  "connectome_sysid_olfactory_tiny",
  "connectome_task_olfactory_tiny",
  "connectome_tiny_circuit",
  "conway_blinker",
  "conway_glider",
  "creature_quadruped_wave",
  "cultural_world_baseline",
  "flow_lenia_single_channel",
  "fly_embodied_tiny",
  "fly_embodied_vnc_tiny",
  "fly_swarm_ecosystem_tiny",
  "fly_swarm_male_aggression_tiny",
  "fly_swarm_tiny",
  "fly_world_ancestral_cpu",
  "gray_scott_coral",
  "lenia_orbium",
  "nca_heart24_pretrained",
  "particle_life_clusters",
  "pd_nca_dish",
  "physarum_network",
  "protocell_default",
  "reaction_network_lotka",
  "search_connectome_tiny_cma",
  "worm_embodied_crawl",
]);

const FALLBACK_CONTROL_SUFFIX =
  /(_control|_shuffled|_random|_no_gap|_no_signals|_no_exchange|_no_composition|_no_externalization|_no_cross_channel|_no_alignment|_no_sensing|_no_deposit|_no_membrane|_non_metabolic|_no_division|_no_competition|_off_niche|_zero_matrix|_frozen|_untrained)$/;

export function classifyPreset(presetId: string): PresetRole {
  if (CONTROL_PRESETS.has(presetId)) return "control";
  if (QUICK_PRESETS.has(presetId)) return "quick";
  if (FALLBACK_CONTROL_SUFFIX.test(presetId)) return "control";
  if (presetId.includes("_tiny")) return "quick";
  return "main";
}

const PRESET_SUBGROUPS: Record<string, Record<string, string>> = {
  connectome: {
    connectome_tiny_circuit: "catalog.group.fly_adult",
    connectome_fly_sugar: "catalog.group.fly_adult",
    connectome_fly_sugar_bitter: "catalog.group.fly_adult",
    connectome_fly_grooming: "catalog.group.fly_adult",
    connectome_mb_tiny_pavlov: "catalog.group.fly_adult",
    connectome_fly_mb_pavlov: "catalog.group.fly_adult",
    connectome_fly_shuffled_control: "catalog.group.fly_adult",
    connectome_fly_mb_no_dan_control: "catalog.group.fly_adult",
    connectome_microns_mm3: "catalog.group.mammalian_cortex",
    connectome_h01_cortex: "catalog.group.mammalian_cortex",
    connectome_microns_mm3_shuffled: "catalog.group.mammalian_cortex",
    connectome_h01_cortex_shuffled: "catalog.group.mammalian_cortex",
    connectome_celegans_302: "catalog.group.other_species",
    connectome_fly_larva_l1: "catalog.group.other_species",
    connectome_platynereis_3d: "catalog.group.other_species",
    connectome_ciona_larva: "catalog.group.other_species",
    connectome_celegans_302_shuffled: "catalog.group.other_species",
    connectome_fly_larva_l1_shuffled: "catalog.group.other_species",
    connectome_platynereis_3d_shuffled: "catalog.group.other_species",
    connectome_ciona_larva_shuffled: "catalog.group.other_species",
    connectome_chimera_worm_fly_mb: "catalog.group.chimera",
    connectome_chimera_worm_fly_mb_shuffled: "catalog.group.chimera",
  },
  search: {
    search_connectome_tiny_cma: "catalog.group.search_connectome",
    search_connectome_fly_cma: "catalog.group.search_connectome",
    search_connectome_fly_map_elites: "catalog.group.search_connectome",
    search_connectome_tiny_random: "catalog.group.search_connectome",
    search_connectome_fly_shuffled_cma: "catalog.group.search_connectome",
    search_creature_gait_cma: "catalog.group.search_creature",
    search_creature_coevolve_cma: "catalog.group.search_creature",
    search_creature_qd_map_elites: "catalog.group.search_creature",
    search_creature_rough_cma: "catalog.group.search_creature",
    search_creature_rough_reflex_cma: "catalog.group.search_creature",
    search_creature_coevolve_random: "catalog.group.search_creature",
    search_lenia_orbium_cma: "catalog.group.search_lenia",
    search_lenia_soup_cma: "catalog.group.search_lenia",
    search_lenia_qd_map_elites: "catalog.group.search_lenia",
    search_lenia_qd_novelty: "catalog.group.search_lenia",
    search_lenia_qd_imgep: "catalog.group.search_lenia",
    search_lenia_orbium_random: "catalog.group.search_lenia",
    search_lenia_qd_random: "catalog.group.search_lenia",
    search_lenia_qd_cma: "catalog.group.search_lenia",
    search_asal_lenia_cell: "catalog.group.search_asal",
    search_asal_lenia_mc_cell: "catalog.group.search_asal",
    search_asal_lenia_mc_illuminate: "catalog.group.search_asal",
    search_asal_lenia_open_endedness: "catalog.group.search_asal",
    search_asal_lenia_cell_random: "catalog.group.search_asal",
    search_asal_lenia_mc_cell_random: "catalog.group.search_asal",
  },
  fly_embodied: {
    fly_embodied_tiny: "catalog.group.embodied_reflex",
    fly_embodied_flywire: "catalog.group.embodied_reflex",
    fly_embodied_flywire_bitter: "catalog.group.embodied_reflex",
    fly_embodied_flywire_shuffled: "catalog.group.embodied_reflex",
    fly_embodied_vnc_tiny: "catalog.group.embodied_cns",
    fly_embodied_banc_vnc: "catalog.group.embodied_cns",
    fly_embodied_malecns_vnc: "catalog.group.embodied_cns",
    fly_embodied_banc_vnc_learned: "catalog.group.embodied_cns",
    fly_embodied_malecns_vnc_learned: "catalog.group.embodied_cns",
    fly_embodied_banc_vnc_shuffled: "catalog.group.embodied_cns",
  },
  cultural_world: {
    cultural_world_baseline: "catalog.group.cultural_layers",
    cultural_world_seasonal_shift: "catalog.group.cultural_layers",
    cultural_world_genetic_only: "catalog.group.cultural_layers",
    cultural_world_lifetime_only: "catalog.group.cultural_layers",
    cultural_world_vertical_only: "catalog.group.cultural_layers",
    cultural_world_compositional: "catalog.group.cultural_cumulative",
    cultural_world_exchange: "catalog.group.cultural_cumulative",
    cultural_world_no_composition: "catalog.group.cultural_cumulative",
    cultural_world_no_externalization: "catalog.group.cultural_cumulative",
    cultural_world_no_exchange_control: "catalog.group.cultural_cumulative",
  },
  fly_swarm: {
    fly_swarm_tiny: "catalog.group.swarm_light",
    fly_swarm_male_aggression_tiny: "catalog.group.swarm_light",
    fly_swarm_ecosystem_tiny: "catalog.group.swarm_light",
    fly_swarm_flywire_24: "catalog.group.swarm_whole_brain",
    fly_swarm_courtship_16: "catalog.group.swarm_whole_brain",
    fly_swarm_male_aggression_12: "catalog.group.swarm_whole_brain",
    fly_swarm_ecosystem_16: "catalog.group.swarm_whole_brain",
    fly_swarm_flywire_no_touch: "catalog.group.swarm_whole_brain",
  },
};

export const SUBGROUP_ORDER: Record<string, string[]> = {
  connectome: [
    "catalog.group.fly_adult",
    "catalog.group.other_species",
    "catalog.group.mammalian_cortex",
    "catalog.group.chimera",
  ],
  fly_embodied: ["catalog.group.embodied_reflex", "catalog.group.embodied_cns"],
  fly_swarm: ["catalog.group.swarm_light", "catalog.group.swarm_whole_brain"],
  cultural_world: ["catalog.group.cultural_layers", "catalog.group.cultural_cumulative"],
  search: [
    "catalog.group.search_lenia",
    "catalog.group.search_creature",
    "catalog.group.search_connectome",
    "catalog.group.search_asal",
  ],
};

export function presetSubgroup(substrate: string, presetId: string): string | null {
  return PRESET_SUBGROUPS[substrate]?.[presetId] ?? null;
}

export function extractRelatedPresetIds(
  negativeControl: string | null | undefined,
  selfId: string,
  allIds: Set<string>,
): string[] {
  if (!negativeControl) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const token of negativeControl.split(/[^a-z0-9_]+/)) {
    if (!token || token === selfId || !allIds.has(token) || seen.has(token)) continue;
    seen.add(token);
    out.push(token);
  }
  return out;
}

/**
 * Fallback i18n keys for presets whose negative_control field describes an in-run toggle
 * or live intervention rather than referencing another preset ID.
 */
export const CONTROL_NOTE_KEY: Record<string, string> = {
  connectome_tiny_circuit: "catalog.control_note.silence_sugar",
  connectome_mb_tiny_pavlov: "catalog.control_note.silence_dopamine",
  fly_embodied_malecns_vnc: "catalog.control_note.switch_shuffled_wiring",
  fly_embodied_vnc_tiny: "catalog.control_note.switch_shuffled_wiring",
  fly_embodied_banc_vnc_learned: "catalog.control_note.shuffled_and_ablation",
  fly_embodied_malecns_vnc_learned: "catalog.control_note.shuffled_and_cross_sex",
  fly_swarm_tiny: "catalog.control_note.toggle_touch_or_shuffle",
  fly_swarm_courtship_16: "catalog.control_note.switch_shuffled_wiring",
  fly_swarm_male_aggression_12: "catalog.control_note.toggle_pheromone_or_shuffle",
  fly_swarm_male_aggression_tiny: "catalog.control_note.toggle_pheromone_or_shuffle",
  fly_swarm_ecosystem_16: "catalog.control_note.switch_shuffled_wiring",
  fly_swarm_ecosystem_tiny: "catalog.control_note.switch_shuffled_wiring",
  fly_world_ancestral_cpu: "catalog.control_note.toggle_signals_or_mutation",
  fly_world_predator_alarm: "catalog.control_note.toggle_signals",
  search_asal_lenia_open_endedness: "catalog.control_note.empty_world",
};

export const DATASET_LABEL_KEY: Record<string, string> = {
  flywire_783: "research.dataset.flywire_783",
  fly_larva_l1: "research.dataset.fly_larva_l1",
  celegans_302: "research.dataset.celegans_302",
  platynereis_3d: "research.dataset.platynereis_3d",
  ciona_larva: "research.dataset.ciona_larva",
  banc_888: "research.dataset.banc_888",
  male_cns_v1: "research.dataset.male_cns_v1",
  microns_mm3: "research.dataset.microns_mm3",
  h01_cortex: "research.dataset.h01_cortex",
  synthetic_tiny: "research.dataset.synthetic_tiny",
  synthetic_mb: "research.dataset.synthetic_mb",
  synthetic_olfactory: "research.dataset.synthetic_olfactory",
  synthetic_fly_embodied: "research.dataset.synthetic_fly_embodied",
  synthetic_cns_embodied: "research.dataset.synthetic_cns_embodied",
};

export const CHOICE_LABEL_KEY: Record<string, string> = {
  f13c: "research.choice.chimera_worm_fly_mb",
  f13b: "research.choice.chimera_brain_in_worm",
  f13a: "research.choice.chimera_worm_crossover",
  level2_vnc: "research.choice.vnc_untuned",
  level2_vnc_tuned: "research.choice.vnc_tuned",
  ramdya: "research.choice.swarm_avoidance",
  aggression: "research.choice.swarm_aggression",
  ecosystem: "research.choice.swarm_ecosystem",
  dialogue: "research.choice.social_dialogue",
  arena: "research.choice.social_arena",
  odor_classification: "research.choice.task_odor",
  short_memory: "research.choice.task_memory",
  nonlinear_xor: "research.choice.task_xor",
  readout_only: "research.choice.scope_readout",
  io_only: "research.choice.scope_io",
  partial_weights: "research.choice.scope_partial",
  olfactory_mb_lh: "research.choice.subcircuit_olfactory",
  full: "research.choice.subcircuit_full",
  reference: "research.choice.wiring_reference",
  shuffled_control: "research.choice.wiring_shuffled",
  synthetic: "research.choice.source_synthetic",
  real: "research.choice.source_real",
  aimon2023: "research.choice.source_aimon",
  door2: "research.choice.source_door",
  benchmark: "research.choice.batch_benchmark",
  screen: "research.choice.batch_screen",
  search: "research.choice.batch_search",
  auto: "research.choice.compute_auto",
  cpu: "research.choice.compute_cpu",
  cuda: "research.choice.compute_cuda",
  numpy: "research.choice.compute_numpy",
  cupy: "research.choice.compute_cupy",
  warp: "research.choice.compute_warp",
  cultural_world_compositional: "preset.cultural_world_compositional.title",
  cultural_world_no_composition: "preset.cultural_world_no_composition.title",
  cultural_world_externalized: "research.choice.cultural_externalized",
  cultural_world_baseline: "preset.cultural_world_baseline.title",
  cultural_world_exchange: "preset.cultural_world_exchange.title",
};

export function resolveChoiceLabel(value: string, t: (key: string) => string): string {
  const dsKey = DATASET_LABEL_KEY[value];
  if (dsKey) {
    const tr = t(dsKey);
    if (tr !== dsKey) return tr;
  }
  const chKey = CHOICE_LABEL_KEY[value];
  if (chKey) {
    const tr = t(chKey);
    if (tr !== chKey) return tr;
  }
  return value;
}
