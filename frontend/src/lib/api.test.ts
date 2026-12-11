import { describe, expect, it } from "vitest";
import { bitAt, circleCells, popcount, unpackFrame, unpackFrames } from "./api";
import { DICTIONARIES, MESSAGE_KEYS, translate } from "../i18n";
import { GLOSSARY, METRIC_HELP, PARAM_HELP, SUBSTRATE_GUIDE } from "../guide/content";
import {
  CHOICE_LABEL_KEY,
  CONTROL_NOTE_KEY,
  DATASET_LABEL_KEY,
  SUBGROUP_ORDER,
  classifyPreset,
  extractRelatedPresetIds,
  presetSubgroup,
  resolveChoiceLabel,
} from "./catalogMeta";

describe("frame decoding", () => {
  it("unpacks header and numpy.packbits payload (big-endian bit order)", () => {
    const header = new TextEncoder().encode(JSON.stringify({ tick: 3, width: 4, height: 2, codec: "bitpack1" }));
    const buf = new Uint8Array(4 + header.length + 1);
    new DataView(buf.buffer).setUint32(0, header.length, false);
    buf.set(header, 4);
    buf[4 + header.length] = 0b10100001;
    const frame = unpackFrame(buf.buffer);
    expect(frame.header.tick).toBe(3);
    expect([0, 1, 2, 3, 4, 5, 6, 7].map((i) => bitAt(frame.bits, i))).toEqual([1, 0, 1, 0, 0, 0, 0, 1]);
  });

  it("handles float32 payloads safely even when JSON header length is not a multiple of 4", () => {
    const header = new TextEncoder().encode(JSON.stringify({ tick: 7, codec: "fly_swarm_v1", num_flies: 1, x: "abc" }));
    expect(header.length % 4).not.toBe(0);
    const payload = new Float32Array([1.25, -2.5, 0.5, 1.0, 1.0, 0.0, 0.0, 0.75]);
    const payloadBytes = new Uint8Array(payload.buffer);
    const buf = new Uint8Array(4 + header.length + payloadBytes.length);
    new DataView(buf.buffer).setUint32(0, header.length, false);
    buf.set(header, 4);
    buf.set(payloadBytes, 4 + header.length);
    const frame = unpackFrame(buf.buffer);
    const aligned = new Uint8Array(frame.bits.byteLength);
    aligned.set(frame.bits);
    const decoded = new Float32Array(aligned.buffer);
    expect(decoded[0]).toBeCloseTo(1.25);
    expect(decoded[1]).toBeCloseTo(-2.5);
    expect(decoded[7]).toBeCloseTo(0.75);
  });
});

describe("circleCells", () => {
  it("matches the server rule (radius 1 => plus shape, clipped at edges)", () => {
    expect(circleCells(4, 4, 1, 8, 8)).toHaveLength(5);
    expect(circleCells(0, 0, 1, 8, 8)).toHaveLength(3);
    expect(circleCells(2, 2, 0, 8, 8)).toEqual([[2, 2]]);
  });
});

describe("i18n", () => {
  it("has every key in both languages", () => {
    for (const key of MESSAGE_KEYS) {
      expect(DICTIONARIES.ja[key]).toBeTruthy();
      expect(DICTIONARIES.en[key]).toBeTruthy();
    }
  });
});

describe("multi-frame decoding", () => {
  it("splits a length-prefixed frame sequence", () => {
    const mk = (tick: number, byte: number) => {
      const header = new TextEncoder().encode(JSON.stringify({ tick, width: 8, height: 1, codec: "bitpack1" }));
      const f = new Uint8Array(4 + header.length + 1);
      new DataView(f.buffer).setUint32(0, header.length, false);
      f.set(header, 4);
      f[4 + header.length] = byte;
      return f;
    };
    const a = mk(1, 0b11000000);
    const b = mk(2, 0b11111111);
    const buf = new Uint8Array(4 + 4 + a.length + 4 + b.length);
    const dv = new DataView(buf.buffer);
    dv.setUint32(0, 2, false);
    dv.setUint32(4, a.length, false);
    buf.set(a, 8);
    dv.setUint32(8 + a.length, b.length, false);
    buf.set(b, 12 + a.length);
    const frames = unpackFrames(buf.buffer);
    expect(frames.map((f) => f.header.tick)).toEqual([1, 2]);
    expect(frames.map((f) => popcount(f.bits))).toEqual([2, 8]);
  });
});

const FORBIDDEN_DOC_PATTERNS: ReadonlyArray<{ label: string; regex: RegExp }> = [
  { label: "F-stage code", regex: /\bF(?:[1-9]|1[0-3])(?:[a-dA-D]|-[AB])?\b/ },
  { label: "S-stage code", regex: /(?<!B3\/)\bS[1-7]\b/ },
  { label: "P-stage code", regex: /\bP[1-7]\b/ },
  { label: "H-hypothesis code", regex: /\bH[1-6]\b/ },
  { label: "Group code", regex: /\bGroup\s+[A-E]\b/ },
  { label: "Stage code", regex: /\bStage\s+\d+\b/ },
  { label: "Phase code", regex: /\bPhase\s+\d+\b/ },
  { label: "Slice code", regex: /\bSlice\s+\d+\b/ },
  { label: "ADR code", regex: /\bADR\s+\d+\b/ },
  { label: "Level code", regex: /\bLevel\s+\d+\b/ },
  { label: "JA Level code", regex: /レベル\s*\d+/ },
  { label: "JA Experiment number", regex: /実験\s*[1-3](?!本)/ },
  { label: "EN Experiment number", regex: /\bExp\.\s*[1-3]\b/ },
  {
    label: "Raw internal identifier",
    regex:
      /\b(?:MODEL_GRADED|SYNAPSE_GAP_JUNCTION|PlacedArtifact|ExperimentSpec|ExecutionProfile|SweepSpec|erase_culture|forbid_exchange|poke_nose|destroy_objects|trigger_climate_shift|destroy_ruins|erase_ruin_inscriptions|seed_migrants|shuffle_wiring|abolish_norms|shuffle_symbols|allow_polities|allow_norms|allow_symbols|symbol_vec|polity_id|emblem_hex|connectome_motif|connectome_shuffled|drosophila_mb|celegans_command|research_campaigns|research_trials|civ_norms_altruism|civ_symbols_polarization|civ_connectome_synchrony|civ_roads_corridors|civ_ruins_renaissance|civ_neuro_polities_survival|cultural_division_of_labor|civ_null_sanity_check|autonomous_hypothesis|observation_horizon|v2_paired_conservation_gated|watcher_alerts|population_collapse|era_transition|ruin_rediscovery|tech_leap|polity_shift|metric_anomaly|suggested_template_id)\b/,
  },
  { label: "Source filename", regex: /LeniaND\.py/ },
];

function collectForbiddenHits(label: string, text: string): string[] {
  const hits: string[] = [];
  for (const rule of FORBIDDEN_DOC_PATTERNS) {
    const m = rule.regex.exec(text);
    if (m) hits.push(`${label} matched ${rule.label} (${JSON.stringify(m[0])}) in ${JSON.stringify(text)}`);
  }
  return hits;
}

describe("UI copy cleanliness", () => {
  it("contains zero internal design-doc codes or raw developer jargon in JA and EN dictionaries", () => {
    const violations: string[] = [];
    for (const lang of ["ja", "en"] as const) {
      for (const [key, val] of Object.entries(DICTIONARIES[lang])) {
        violations.push(...collectForbiddenHits(`${lang}.${key}`, val));
      }
    }
    expect(violations).toEqual([]);
  });

  it("contains zero internal design-doc codes in guide content, param help, metric help, and glossary", () => {
    const violations: string[] = [];
    for (const [slug, g] of Object.entries(SUBSTRATE_GUIDE)) {
      const fields: Array<[string, string | string[]]> = [
        ["title", g.title],
        ["oneLine", g.oneLine],
        ["what", g.what],
        ["watch", g.watch],
        ["tryThis", g.tryThis],
        ["controls", g.controls],
        ["canSay", g.canSay],
        ["cannotSay", g.cannotSay],
      ];
      for (const [fname, raw] of fields) {
        const items = Array.isArray(raw) ? raw : [raw];
        for (const item of items) violations.push(...collectForbiddenHits(`guide.${slug}.${fname}`, item));
      }
    }
    for (const [k, v] of Object.entries(PARAM_HELP)) violations.push(...collectForbiddenHits(`param.${k}`, v));
    for (const [k, v] of Object.entries(METRIC_HELP)) violations.push(...collectForbiddenHits(`metric.${k}`, v));
    for (const entry of GLOSSARY) {
      violations.push(...collectForbiddenHits(`glossary.term`, entry.term));
      violations.push(...collectForbiddenHits(`glossary.text`, entry.text));
    }
    expect(violations).toEqual([]);
  });

  it("contains zero stiff spec jargon or raw variable leaks in Japanese dictionary and guide content", () => {
    const stiffJaRegex =
      /intact フラグ|次数保存シャッフル|陰性対照|負対照|外部記憶オブジェクト|非同期に習得|非同期学習|条件アーム|因果介入アーム|帰無対照|偽陽性ガード|検証ホライズン|有界メモリ|保存則元帳|外発スコア|昇格ブロック|sugar_grn|bitter_grn|cupy \/ jax_cuda|teacher_id|obs_fraction|bin_ms|noise_sd|skill_energy_cost|alignment_weight|sig1_alarm|f_poi|cc_abs|w_syn|bff_noheads|脊髄\s*VNC|脊髄（VNC）/;
    const hits: string[] = [];
    const check = (label: string, text: string) => {
      const m = stiffJaRegex.exec(text);
      if (m) hits.push(`${label} matched ${JSON.stringify(m[0])} in ${JSON.stringify(text)}`);
    };
    for (const [key, val] of Object.entries(DICTIONARIES.ja)) {
      check(`ja.${key}`, val);
    }
    for (const [slug, g] of Object.entries(SUBSTRATE_GUIDE)) {
      const fields: Array<[string, string | string[]]> = [
        ["title", g.title],
        ["oneLine", g.oneLine],
        ["what", g.what],
        ["watch", g.watch],
        ["tryThis", g.tryThis],
        ["controls", g.controls],
        ["canSay", g.canSay],
        ["cannotSay", g.cannotSay],
      ];
      for (const [fname, raw] of fields) {
        const items = Array.isArray(raw) ? raw : [raw];
        for (const item of items) check(`guide.${slug}.${fname}`, item);
      }
    }
    for (const [k, v] of Object.entries(PARAM_HELP)) check(`param.${k}`, v);
    for (const [k, v] of Object.entries(METRIC_HELP)) check(`metric.${k}`, v);
    for (const entry of GLOSSARY) {
      check(`glossary.term`, entry.term);
      check(`glossary.text`, entry.text);
    }
    expect(hits).toEqual([]);
  });
});

describe("catalogMeta", () => {
  it("never misclassifies empirical main presets as comparison controls", () => {
    const mainOrQuick = [
      "connectome_microns_mm3",
      "connectome_h01_cortex",
      "connectome_celegans_302",
      "connectome_fly_larva_l1",
      "connectome_platynereis_3d",
      "connectome_ciona_larva",
      "connectome_chimera_worm_fly_mb",
      "cultural_world_baseline",
      "civilization_world_polities",
      "fly_embodied_flywire",
      "worm_embodied_crawl",
    ];
    for (const id of mainOrQuick) {
      expect(classifyPreset(id)).not.toBe("control");
    }
    expect(classifyPreset("civilization_world_polities")).toBe("quick");

    const trueControls = [
      "connectome_microns_mm3_shuffled",
      "connectome_h01_cortex_shuffled",
      "civilization_world_no_norms",
      "civilization_world_random_symbols",
      "cultural_world_genetic_only",
      "cultural_world_no_composition",
      "fly_embodied_flywire_shuffled",
      "protocell_no_membrane",
      "search_lenia_qd_cma",
    ];
    for (const id of trueControls) {
      expect(classifyPreset(id)).toBe("control");
    }
  });

  it("extracts companion preset IDs cleanly without including self", () => {
    const allIds = new Set(["connectome_microns_mm3", "connectome_microns_mm3_shuffled", "bff_reference", "bff_no_execution", "bff_no_mutation"]);
    expect(extractRelatedPresetIds("connectome_microns_mm3_shuffled", "connectome_microns_mm3", allIds)).toEqual([
      "connectome_microns_mm3_shuffled",
    ]);
    expect(extractRelatedPresetIds("connectome_microns_mm3", "connectome_microns_mm3", allIds)).toEqual([]);
    expect(extractRelatedPresetIds("presets bff_no_execution (no execution) and bff_no_mutation", "bff_reference", allIds)).toEqual([
      "bff_no_execution",
      "bff_no_mutation",
    ]);
  });

  it("references valid JA and EN i18n keys across all metadata tables", () => {
    const jaDict = DICTIONARIES.ja as Record<string, string>;
    const enDict = DICTIONARIES.en as Record<string, string>;
    const referencedKeys = [
      ...Object.values(DATASET_LABEL_KEY),
      ...Object.values(CHOICE_LABEL_KEY),
      ...Object.values(CONTROL_NOTE_KEY),
      ...Object.values(SUBGROUP_ORDER).flat(),
    ];
    for (const k of referencedKeys) {
      expect(jaDict[k], `missing JA key: ${k}`).toBeTruthy();
      expect(enDict[k], `missing EN key: ${k}`).toBeTruthy();
    }

    expect(resolveChoiceLabel("f13c", (k) => translate("ja", k))).not.toBe("f13c");
    expect(resolveChoiceLabel("level2_vnc", (k) => translate("en", k))).not.toBe("level2_vnc");
    expect(SUBGROUP_ORDER.connectome).toContain(presetSubgroup("connectome", "connectome_microns_mm3"));
    expect(SUBGROUP_ORDER.fly_embodied).toContain(presetSubgroup("fly_embodied", "fly_embodied_banc_vnc"));
  });
});
