// Browser-operated Autonomous Research Agent panel:
// Launches bounded multi-seed controlled comparisons + midpoint causal interventions,
// live-polls progress, renders statistical comparisons & per-seed trials,
// and links completed campaigns (including rejected null controls) to the Discovery Ledger.
import { useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  api,
  ApiError,
  type CreateResearchCampaignRequest,
  type ResearchCampaignDetail,
  type ResearchCampaignStatus,
  type ResearchCampaignSummary,
  type ResearchCampaignVerdict,
  type ResearchComparisonStats,
  type ResearchDirection,
  type ResearchHypothesisTemplate,
  type ResearchSeedPair,
  type ResearchTrialInfo,
} from "../lib/api";
import { classifyPreset } from "../lib/catalogMeta";
import { SUBSTRATE_CAMPAIGN_INTERVENTIONS } from "../lib/substrates";
import { useLang, useT } from "../i18n";

type LauncherMode = "template" | "custom";

interface InterventionOption {
  value: string;
  labelKey: string;
  kind: string | null;
  payload: Record<string, unknown>;
}

const NONE_INTERVENTION: InterventionOption = {
  value: "none",
  labelKey: "agent.custom.intervention.none",
  kind: null,
  payload: {},
};

function readCampaignParamFromHash(): string | null {
  try {
    const hash = window.location.hash || "";
    const qIdx = hash.indexOf("?");
    if (qIdx < 0) return null;
    const params = new URLSearchParams(hash.slice(qIdx + 1));
    const cid = params.get("campaign");
    return cid && cid.trim() ? cid.trim() : null;
  } catch {
    return null;
  }
}

function isActiveStatus(status: ResearchCampaignStatus): boolean {
  return status === "queued" || status === "running";
}

function statusBadgeStyle(status: ResearchCampaignStatus): { background: string; color: string } {
  switch (status) {
    case "completed":
      return { background: "#10b981", color: "#fff" };
    case "running":
    case "queued":
      return { background: "#3b82f6", color: "#fff" };
    case "cancelled":
    case "budget_exceeded":
      return { background: "#f59e0b", color: "#111827" };
    case "failed":
      return { background: "#ef4444", color: "#fff" };
  }
}

function verdictBadgeStyle(verdict: ResearchCampaignVerdict): { background: string; color: string } {
  switch (verdict) {
    case "validated":
      return { background: "#059669", color: "#fff" };
    case "rejected":
      return { background: "#e11d48", color: "#fff" };
    case "inconclusive":
      return { background: "#d97706", color: "#fff" };
  }
}

function armStats(trials: ResearchTrialInfo[], arm: ResearchTrialInfo["arm"]): { mean: number | null; sd: number | null; n: number } {
  const vals = trials
    .filter((tr) => tr.arm === arm && typeof tr.primary_value === "number" && Number.isFinite(tr.primary_value))
    .map((tr) => tr.primary_value as number);
  const n = vals.length;
  if (n === 0) return { mean: null, sd: null, n: 0 };
  const mean = vals.reduce((s, v) => s + v, 0) / n;
  if (n < 2) return { mean, sd: null, n };
  const variance = vals.reduce((s, v) => s + (v - mean) * (v - mean), 0) / (n - 1);
  return { mean, sd: Math.sqrt(variance), n };
}

function fmtMeanSd(mean: number | null | undefined, sd: number | null | undefined): string {
  if (typeof mean !== "number" || !Number.isFinite(mean)) return "—";
  const mStr = Math.abs(mean) >= 100 ? mean.toFixed(1) : mean.toFixed(3);
  if (typeof sd === "number" && Number.isFinite(sd)) {
    const sStr = Math.abs(sd) >= 100 ? sd.toFixed(1) : sd.toFixed(3);
    return `${mStr} ± ${sStr}`;
  }
  return mStr;
}

function fmtResidual(val: number | null | undefined): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  return val === 0 ? "0" : val.toExponential(1);
}

function metricLabel(metric: string, t: (k: string) => string): string {
  const key = `metric.${metric}`;
  const tr = t(key);
  return tr !== key ? tr : metric;
}

function interventionLabel(kind: string, t: (k: string) => string): string {
  const key = `agent.custom.intervention.${kind}`;
  const tr = t(key);
  return tr !== key ? tr : kind;
}

function presetTitle(presetId: string, t: (k: string) => string): string {
  const key = `preset.${presetId}.title`;
  const tr = t(key);
  return tr !== key ? tr : presetId;
}

function formatHypothesisRows(
  hyp: Record<string, unknown>,
  t: (k: string) => string,
): Array<{ key: string; label: string; value: string }> {
  const rows: Array<{ key: string; label: string; value: string }> = [];
  if (typeof hyp.null_hypothesis_key === "string" && hyp.null_hypothesis_key) {
    const tr = t(hyp.null_hypothesis_key);
    rows.push({
      key: "null_hypothesis",
      label: t("agent.null_label"),
      value: tr !== hyp.null_hypothesis_key ? tr : hyp.null_hypothesis_key,
    });
  } else if (typeof hyp.null_hypothesis === "string" && hyp.null_hypothesis) {
    rows.push({ key: "null_hypothesis", label: t("agent.null_label"), value: hyp.null_hypothesis });
  }
  if (typeof hyp.treatment_preset_id === "string" && hyp.treatment_preset_id) {
    rows.push({
      key: "treatment",
      label: t("agent.custom.treatment"),
      value: presetTitle(hyp.treatment_preset_id, t),
    });
  }
  if (typeof hyp.control_preset_id === "string" && hyp.control_preset_id) {
    rows.push({
      key: "control",
      label: t("agent.custom.control"),
      value: presetTitle(hyp.control_preset_id, t),
    });
  }
  if (typeof hyp.primary_metric === "string" && hyp.primary_metric) {
    rows.push({
      key: "primary_metric",
      label: t("agent.custom.metric"),
      value: metricLabel(hyp.primary_metric, t),
    });
  }
  if (typeof hyp.expected_direction === "string" && hyp.expected_direction) {
    const dirKey = `agent.direction.${hyp.expected_direction}`;
    const dirTr = t(dirKey);
    rows.push({
      key: "direction",
      label: t("agent.direction_label"),
      value: dirTr !== dirKey ? dirTr : hyp.expected_direction,
    });
  }
  if (typeof hyp.intervention_kind === "string" && hyp.intervention_kind) {
    rows.push({
      key: "intervention",
      label: t("agent.custom.intervention"),
      value: interventionLabel(hyp.intervention_kind, t),
    });
  }
  return rows;
}

function ComparisonStatCard({
  title,
  stats,
  treatmentFallback,
  referenceFallback,
  conservationResidual,
}: {
  title: string;
  stats: ResearchComparisonStats;
  treatmentFallback: { mean: number | null; sd: number | null; n: number };
  referenceFallback: { mean: number | null; sd: number | null; n: number };
  conservationResidual: number | null;
}) {
  const t = useT();
  const tMean = typeof stats.treatment_mean === "number" ? stats.treatment_mean : treatmentFallback.mean;
  const tSd = typeof stats.treatment_sd === "number" ? stats.treatment_sd : treatmentFallback.sd;
  const rMean =
    typeof stats.control_mean === "number"
      ? stats.control_mean
      : typeof stats.reference_mean === "number"
        ? stats.reference_mean
        : referenceFallback.mean;
  const rSd =
    typeof stats.control_sd === "number"
      ? stats.control_sd
      : typeof stats.reference_sd === "number"
        ? stats.reference_sd
        : referenceFallback.sd;
  const diff = typeof stats.mean_difference === "number" && Number.isFinite(stats.mean_difference) ? stats.mean_difference : null;
  const ci =
    Array.isArray(stats.mean_difference_ci95) &&
    stats.mean_difference_ci95.length === 2 &&
    typeof stats.mean_difference_ci95[0] === "number" &&
    typeof stats.mean_difference_ci95[1] === "number"
      ? stats.mean_difference_ci95
      : null;
  const delta = typeof stats.cliffs_delta === "number" && Number.isFinite(stats.cliffs_delta) ? stats.cliffs_delta : null;
  const pRaw = stats.permutation?.p_value ?? stats.p_value;
  const pVal = typeof pRaw === "number" && Number.isFinite(pRaw) ? pRaw : null;

  return (
    <div
      className="panel"
      style={{
        margin: 0,
        padding: "0.65rem 0.8rem",
        background: "rgba(15, 23, 42, 0.22)",
      }}
    >
      <div style={{ fontWeight: 600, marginBottom: "0.45rem" }}>{title}</div>
      <dl className="stats small mono" style={{ margin: 0 }}>
        <dt>{t("agent.detail.treatment_mean")}</dt>
        <dd>{fmtMeanSd(tMean, tSd)}</dd>
        <dt>{t("agent.detail.reference_mean")}</dt>
        <dd>{fmtMeanSd(rMean, rSd)}</dd>
        <dt>{t("agent.detail.mean_diff")}</dt>
        <dd>
          {diff !== null ? (diff >= 0 ? `+${diff.toFixed(4)}` : diff.toFixed(4)) : "—"}
          {ci ? ` [${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]` : ""}
        </dd>
        <dt>{t("agent.detail.cliffs_delta")}</dt>
        <dd>{delta !== null ? delta.toFixed(3) : "—"}</dd>
        <dt>{t("agent.detail.p_value")}</dt>
        <dd>{pVal !== null ? pVal.toPrecision(3) : "—"}</dd>
        <dt>{t("agent.detail.conservation")}</dt>
        <dd>{fmtResidual(conservationResidual)}</dd>
      </dl>
    </div>
  );
}

const SLOPE_COLORS = ["#38bdf8", "#a855f7", "#f59e0b", "#10b981", "#f43f5e", "#eab308", "#ec4899", "#22d3ee"];

function deriveSeedPairs(detail: ResearchCampaignDetail): ResearchSeedPair[] {
  if (Array.isArray(detail.report?.seed_pairs) && detail.report.seed_pairs.length > 0) {
    return detail.report.seed_pairs;
  }
  const bySeed = new Map<number, { treatment: number | null; control: number | null; intervention: number | null }>();
  for (const tr of detail.trials) {
    const entry = bySeed.get(tr.seed) ?? { treatment: null, control: null, intervention: null };
    if (tr.arm === "treatment") entry.treatment = tr.primary_value;
    else if (tr.arm === "control") entry.control = tr.primary_value;
    else if (tr.arm === "intervention") entry.intervention = tr.primary_value;
    bySeed.set(tr.seed, entry);
  }
  return Array.from(bySeed.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([seed, vals]) => ({
      seed,
      treatment: vals.treatment,
      control: vals.control,
      intervention: vals.intervention,
      delta: vals.treatment !== null && vals.control !== null ? vals.treatment - vals.control : null,
      intervention_delta:
        vals.treatment !== null && vals.intervention !== null ? vals.treatment - vals.intervention : null,
    }));
}

function PairedSeedSlopeChart({
  pairs,
  pairedCount,
  missingCount,
  conservationOk,
  maxResidual,
}: {
  pairs: ResearchSeedPair[];
  pairedCount: number;
  missingCount: number;
  conservationOk: boolean;
  maxResidual: number | null;
}) {
  const t = useT();
  const tr = (k: string, fb: string) => (t(k) !== k ? t(k) : fb);
  const hasIntervention = pairs.some((p) => typeof p.intervention === "number" && Number.isFinite(p.intervention));
  const allVals: number[] = [];
  for (const p of pairs) {
    if (typeof p.treatment === "number" && Number.isFinite(p.treatment)) allVals.push(p.treatment);
    if (typeof p.control === "number" && Number.isFinite(p.control)) allVals.push(p.control);
    if (typeof p.intervention === "number" && Number.isFinite(p.intervention)) allVals.push(p.intervention);
  }
  if (allVals.length === 0) return null;

  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const span = rawMax - rawMin > 1e-9 ? rawMax - rawMin : Math.max(1, Math.abs(rawMax) * 0.2 || 1);
  const yMin = rawMin - span * 0.1;
  const yMax = rawMax + span * 0.1;

  const W = 440;
  const H = 160;
  const padL = 52;
  const padR = 24;
  const padT = 18;
  const padB = 28;
  const plotH = H - padT - padB;
  const yOf = (v: number) => padT + plotH * (1 - (v - yMin) / Math.max(1e-9, yMax - yMin));
  const xTreat = padL + 24;
  const xCtrl = hasIntervention ? (padL + W - padR) * 0.5 : W - padR - 24;
  const xIntv = W - padR - 24;

  return (
    <div
      className="panel"
      data-testid="agent-slope-chart"
      style={{
        margin: "0 0 0.85rem 0",
        padding: "0.65rem 0.8rem",
        background: "rgba(15, 23, 42, 0.2)",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.4rem",
          marginBottom: "0.45rem",
        }}
      >
        <strong className="small">{tr("agent.slope.title", "シード別の変化（ペア比較グラフ）")}</strong>
        <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", alignItems: "center" }}>
          <span className="badge mono" data-testid="agent-paired-count">
            {tr("agent.slope.paired_count", "ペア比較：{n} シード").replace("{n}", String(pairedCount))}
          </span>
          {missingCount > 0 && (
            <span className="badge badge-control" data-testid="agent-missing-seeds">
              {tr("agent.slope.missing_seeds", "欠損シード：{n}").replace("{n}", String(missingCount))}
            </span>
          )}
          <span
            className="badge"
            data-testid="agent-conservation-gate"
            style={{
              background: conservationOk ? "#059669" : "#e11d48",
              color: "#fff",
            }}
            title={`max_residual=${fmtResidual(maxResidual)}`}
          >
            {conservationOk
              ? `✓ ${tr("agent.conservation.ok", "資源バランス正常")}`
              : `⚠ ${tr("agent.conservation.fail", "資源バランスにズレが見つかったため判定を保留")}`}{" "}
            ({fmtResidual(maxResidual)})
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: "100%", maxWidth: "560px", height: "auto", display: "block" }}
        role="img"
        aria-label={tr("agent.slope.title", "Per-seed paired slope chart")}
      >
        {/* Horizontal reference lines */}
        {[rawMin, (rawMin + rawMax) * 0.5, rawMax].map((tickVal, idx) => {
          const yy = yOf(tickVal);
          return (
            <g key={idx}>
              <line x1={padL} y1={yy} x2={W - padR} y2={yy} stroke="rgba(148,163,184,0.22)" strokeDasharray="3,3" />
              <text x={padL - 6} y={yy + 3} textAnchor="end" fontSize="9.5" fill="rgba(148,163,184,0.85)" fontFamily="monospace">
                {Math.abs(tickVal) >= 100 ? tickVal.toFixed(0) : tickVal.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Vertical axis guides */}
        <line x1={xTreat} y1={padT} x2={xTreat} y2={H - padB} stroke="rgba(148,163,184,0.3)" />
        <line x1={xCtrl} y1={padT} x2={xCtrl} y2={H - padB} stroke="rgba(148,163,184,0.3)" />
        {hasIntervention && <line x1={xIntv} y1={padT} x2={xIntv} y2={H - padB} stroke="rgba(148,163,184,0.3)" />}

        {/* Per-seed slope segments & dots */}
        {pairs.map((p, idx) => {
          const col = SLOPE_COLORS[idx % SLOPE_COLORS.length];
          const yt = typeof p.treatment === "number" && Number.isFinite(p.treatment) ? yOf(p.treatment) : null;
          const yc = typeof p.control === "number" && Number.isFinite(p.control) ? yOf(p.control) : null;
          const yi = typeof p.intervention === "number" && Number.isFinite(p.intervention) ? yOf(p.intervention) : null;
          return (
            <g key={p.seed}>
              {yt !== null && yc !== null && (
                <line x1={xTreat} y1={yt} x2={xCtrl} y2={yc} stroke={col} strokeWidth="2" strokeOpacity="0.88" />
              )}
              {hasIntervention && yc !== null && yi !== null && (
                <line x1={xCtrl} y1={yc} x2={xIntv} y2={yi} stroke={col} strokeWidth="1.6" strokeDasharray="4,2" strokeOpacity="0.85" />
              )}
              {yt !== null && (
                <circle cx={xTreat} cy={yt} r="4" fill={col}>
                  <title>{`seed ${p.seed} · ${t("agent.arm.treatment")}: ${p.treatment!.toFixed(3)}`}</title>
                </circle>
              )}
              {yc !== null && (
                <circle cx={xCtrl} cy={yc} r="4" fill={col}>
                  <title>{`seed ${p.seed} · ${t("agent.arm.control")}: ${p.control!.toFixed(3)}`}</title>
                </circle>
              )}
              {hasIntervention && yi !== null && (
                <circle cx={xIntv} cy={yi} r="4" fill={col}>
                  <title>{`seed ${p.seed} · ${t("agent.arm.intervention")}: ${p.intervention!.toFixed(3)}`}</title>
                </circle>
              )}
            </g>
          );
        })}

        {/* Column labels */}
        <text x={xTreat} y={H - 8} textAnchor="middle" fontSize="10.5" fill="currentColor">
          {t("agent.arm.treatment")}
        </text>
        <text x={xCtrl} y={H - 8} textAnchor="middle" fontSize="10.5" fill="currentColor">
          {t("agent.arm.control")}
        </text>
        {hasIntervention && (
          <text x={xIntv} y={H - 8} textAnchor="middle" fontSize="10.5" fill="currentColor">
            {t("agent.arm.intervention")}
          </text>
        )}
      </svg>

      <div className="small mono muted" style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", marginTop: "0.25rem" }}>
        {pairs.map((p, idx) => (
          <span key={p.seed} style={{ display: "inline-flex", alignItems: "center", gap: "0.25rem" }}>
            <span
              style={{
                display: "inline-block",
                width: "8px",
                height: "8px",
                borderRadius: "50%",
                background: SLOPE_COLORS[idx % SLOPE_COLORS.length],
              }}
            />
            #{p.seed}
            {p.delta !== null ? ` (${p.delta >= 0 ? "+" : ""}${p.delta.toFixed(2)})` : ""}
          </span>
        ))}
      </div>
    </div>
  );
}

export function ResearchAgentPanel() {
  const t = useT();
  const lang = useLang((s) => s.lang);
  const qc = useQueryClient();

  const [mode, setMode] = useState<LauncherMode>("template");
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>("");
  const [customTitle, setCustomTitle] = useState<string>("");
  const [treatmentPresetId, setTreatmentPresetId] = useState<string>("civilization_world_polities");
  const [controlPresetId, setControlPresetId] = useState<string>("civilization_world_no_norms");
  const [customMetric, setCustomMetric] = useState<string>("altruistic_transfers");
  const [customDirection, setCustomDirection] = useState<ResearchDirection>("greater");
  const [customIntervention, setCustomIntervention] = useState<string>("abolish_norms");

  const [seedCount, setSeedCount] = useState<number>(3);
  const [horizonTicks, setHorizonTicks] = useState<number>(140);
  const [maxWalltime, setMaxWalltime] = useState<number>(180);
  const [includeCausal, setIncludeCausal] = useState<boolean>(true);

  const [selectedCampaignId, setSelectedCampaignId] = useState<string | null>(() => readCampaignParamFromHash());
  const [busy, setBusy] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);

  // Sync deep-link ?campaign=<id> on hash changes
  useEffect(() => {
    const onHash = () => {
      const cid = readCampaignParamFromHash();
      if (cid) setSelectedCampaignId(cid);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const templatesQ = useQuery({
    queryKey: ["research-agent-templates"],
    queryFn: api.researchAgentTemplates,
    staleTime: 60_000,
  });
  const presetsQ = useQuery({ queryKey: ["presets"], queryFn: api.presets, staleTime: 60_000 });
  const substratesQ = useQuery({ queryKey: ["substrates"], queryFn: api.substrates, staleTime: 60_000 });
  const campaignsQ = useQuery({
    queryKey: ["research-agent-campaigns"],
    queryFn: api.researchAgentCampaigns,
    refetchInterval: (q) => (q.state.data?.some((c) => isActiveStatus(c.status)) ? 1500 : false),
  });
  const detailQ = useQuery({
    queryKey: ["research-agent-campaign", selectedCampaignId],
    queryFn: () => api.researchAgentCampaign(selectedCampaignId!),
    enabled: selectedCampaignId !== null,
    refetchInterval: (q) => (q.state.data && isActiveStatus(q.state.data.status) ? 1500 : false),
  });

  const templates = useMemo(() => templatesQ.data ?? [], [templatesQ.data]);
  const campaigns = useMemo(() => campaignsQ.data ?? [], [campaignsQ.data]);
  const presets = useMemo(() => presetsQ.data ?? [], [presetsQ.data]);
  const substrates = useMemo(() => substratesQ.data ?? [], [substratesQ.data]);

  const selectedTemplate: ResearchHypothesisTemplate | null = useMemo(
    () => templates.find((tpl) => tpl.id === selectedTemplateId) ?? templates[0] ?? null,
    [templates, selectedTemplateId],
  );

  // Initialize template defaults once templates arrive.
  useEffect(() => {
    if (!selectedTemplateId && templates.length > 0) {
      const first = templates[0];
      setSelectedTemplateId(first.id);
      setSeedCount(Math.max(2, Math.min(8, first.default_seeds.length || 3)));
      setHorizonTicks(Math.max(20, Math.min(1000, first.default_horizon || 140)));
      setIncludeCausal(first.intervention_kind !== null);
    }
  }, [templates, selectedTemplateId]);

  // Auto-select latest campaign if none selected yet.
  useEffect(() => {
    if (selectedCampaignId === null && campaigns.length > 0) {
      setSelectedCampaignId(campaigns[0].id);
    }
  }, [campaigns, selectedCampaignId]);

  // Keep campaign list synced when detail transitions to a terminal state.
  useEffect(() => {
    if (detailQ.data && !isActiveStatus(detailQ.data.status)) {
      const listMatch = campaigns.find((c) => c.id === detailQ.data!.id);
      if (listMatch && (listMatch.status !== detailQ.data.status || listMatch.discovery_id !== detailQ.data.discovery_id)) {
        void qc.invalidateQueries({ queryKey: ["research-agent-campaigns"] });
      }
    }
  }, [detailQ.data, campaigns, qc]);

  const selectTemplate = (tpl: ResearchHypothesisTemplate) => {
    setSelectedTemplateId(tpl.id);
    setSeedCount(Math.max(2, Math.min(8, tpl.default_seeds.length || 3)));
    setHorizonTicks(Math.max(20, Math.min(1000, tpl.default_horizon || 140)));
    setIncludeCausal(tpl.intervention_kind !== null);
  };

  // Custom mode preset & metric alignment
  const treatmentPreset = useMemo(
    () => presets.find((p) => p.id === treatmentPresetId) ?? presets[0] ?? null,
    [presets, treatmentPresetId],
  );
  const compatibleControls = useMemo(() => {
    if (!treatmentPreset) return presets;
    const same = presets.filter((p) => p.substrate === treatmentPreset.substrate);
    return same.length > 0 ? same : presets;
  }, [presets, treatmentPreset]);

  const availableMetrics = useMemo(() => {
    const out: string[] = [];
    const seen = new Set<string>();
    const add = (m: string) => {
      if (m && !seen.has(m)) {
        seen.add(m);
        out.push(m);
      }
    };
    const obs = (treatmentPreset?.spec.experiment as { observations?: { metrics?: string[] } } | undefined)
      ?.observations?.metrics;
    for (const m of obs ?? []) add(m);
    const manifest = substrates.find((s) => s.slug === treatmentPreset?.substrate);
    for (const m of manifest?.metrics ?? []) add(m.id);
    return out;
  }, [treatmentPreset, substrates]);

  useEffect(() => {
    if (!treatmentPreset) return;
    if (!compatibleControls.some((p) => p.id === controlPresetId)) {
      const preferred =
        compatibleControls.find((p) => classifyPreset(p.id) === "control") ?? compatibleControls[0];
      if (preferred) setControlPresetId(preferred.id);
    }
  }, [treatmentPreset, compatibleControls, controlPresetId]);

  useEffect(() => {
    if (availableMetrics.length > 0 && !availableMetrics.includes(customMetric)) {
      setCustomMetric(availableMetrics[0]);
    }
  }, [availableMetrics, customMetric]);

  // Dynamically build midpoint causal intervention options for the selected substrate
  const substrateInterventions: InterventionOption[] = useMemo(() => {
    const slug = treatmentPreset?.substrate ?? "";
    const out: InterventionOption[] = [NONE_INTERVENTION];
    const seen = new Set<string>(["none"]);
    const known = SUBSTRATE_CAMPAIGN_INTERVENTIONS[slug] ?? [];
    for (const item of known) {
      if (!seen.has(item.kind)) {
        seen.add(item.kind);
        out.push({ value: item.kind, labelKey: item.labelKey, kind: item.kind, payload: item.payload });
      }
    }
    const manifest = substrates.find((s) => s.slug === slug);
    for (const raw of manifest?.interventions ?? []) {
      const kind = typeof raw === "string" ? raw : (raw.kind ?? raw.id ?? "");
      if (!kind || seen.has(kind)) continue;
      seen.add(kind);
      const labelKey =
        typeof raw === "object" && raw.label_key ? raw.label_key : `agent.custom.intervention.${kind}`;
      out.push({ value: kind, labelKey, kind, payload: {} });
    }
    return out;
  }, [treatmentPreset, substrates]);

  useEffect(() => {
    if (!substrateInterventions.some((o) => o.value === customIntervention)) {
      setCustomIntervention("none");
    }
  }, [substrateInterventions, customIntervention]);

  const activeInterventionOption = useMemo(() => {
    if (mode === "template") {
      return selectedTemplate?.intervention_kind
        ? { kind: selectedTemplate.intervention_kind, payload: selectedTemplate.intervention_payload }
        : { kind: null, payload: {} };
    }
    const found = substrateInterventions.find((o) => o.value === customIntervention);
    return found ? { kind: found.kind, payload: found.payload } : { kind: null, payload: {} };
  }, [mode, selectedTemplate, substrateInterventions, customIntervention]);

  const hasCausalIntervention = activeInterventionOption.kind !== null;
  const clampedSeedCount = Math.max(2, Math.min(8, Math.round(seedCount) || 2));
  const clampedHorizon = Math.max(20, Math.min(1000, Math.round(horizonTicks) || 100));
  const clampedWalltime = Math.max(10, Math.min(1800, Math.round(maxWalltime) || 120));
  const generatedSeeds = useMemo(
    () => Array.from({ length: clampedSeedCount }, (_, i) => 101 + i),
    [clampedSeedCount],
  );
  const armsCount = includeCausal && hasCausalIntervention ? 3 : 2;
  const plannedTrials = clampedSeedCount * armsCount;

  const launchCampaign = async () => {
    setBusy(true);
    setActionError(null);
    try {
      let body: CreateResearchCampaignRequest;
      if (mode === "template" && selectedTemplate) {
        body = {
          template_id: selectedTemplate.id,
          seeds: generatedSeeds,
          horizon_ticks: clampedHorizon,
          max_walltime_seconds: clampedWalltime,
          max_runs: Math.max(plannedTrials, 24),
          include_causal_intervention: includeCausal && hasCausalIntervention,
        };
      } else {
        body = {
          title: customTitle.trim() || undefined,
          treatment_preset_id: treatmentPreset?.id ?? treatmentPresetId,
          control_preset_id: controlPresetId,
          primary_metric: customMetric,
          expected_direction: customDirection,
          intervention_kind: activeInterventionOption.kind,
          intervention_payload: activeInterventionOption.payload,
          seeds: generatedSeeds,
          horizon_ticks: clampedHorizon,
          max_walltime_seconds: clampedWalltime,
          max_runs: Math.max(plannedTrials, 24),
          include_causal_intervention: includeCausal && hasCausalIntervention,
        };
      }
      const created = await api.createResearchAgentCampaign(body);
      setSelectedCampaignId(created.id);
      await qc.invalidateQueries({ queryKey: ["research-agent-campaigns"] });
    } catch (e) {
      setActionError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  const cancelCampaign = async (campaignId: string) => {
    setActionError(null);
    try {
      await api.cancelResearchAgentCampaign(campaignId);
      await qc.invalidateQueries({ queryKey: ["research-agent-campaigns"] });
      await qc.invalidateQueries({ queryKey: ["research-agent-campaign", campaignId] });
    } catch (e) {
      setActionError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const detail: ResearchCampaignDetail | undefined = detailQ.data;
  const treatmentArmSummary = useMemo(() => armStats(detail?.trials ?? [], "treatment"), [detail]);
  const controlArmSummary = useMemo(() => armStats(detail?.trials ?? [], "control"), [detail]);
  const interventionArmSummary = useMemo(() => armStats(detail?.trials ?? [], "intervention"), [detail]);
  const maxResidual = useMemo(() => {
    if (typeof detail?.report?.stats?.conservation_max_residual === "number") {
      return detail.report.stats.conservation_max_residual;
    }
    const residuals = (detail?.trials ?? [])
      .map((tr) => tr.conservation_residual)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    return residuals.length > 0 ? Math.max(...residuals) : null;
  }, [detail]);

  const progressPct = (c: ResearchCampaignSummary) =>
    c.progress_total > 0 ? Math.min(100, Math.round((c.progress_done / c.progress_total) * 100)) : 0;

  return (
    <div data-testid="research-agent-panel">
      {/* Launcher */}
      <div className="panel" data-testid="research-agent-launcher" style={{ marginBottom: "0.85rem" }}>
        <div className="lab-head" style={{ marginBottom: "0.55rem" }}>
          <div>
            <h3 style={{ margin: 0 }}>{t("agent.title")}</h3>
            <p className="muted small" style={{ margin: "0.2rem 0 0" }}>
              {t("agent.subtitle")}
            </p>
          </div>
          <div className="toolbar" role="group">
            <button
              type="button"
              data-testid="agent-mode-template"
              className={mode === "template" ? "" : "ghost"}
              onClick={() => setMode("template")}
            >
              {t("agent.mode.template")} ({templates.length})
            </button>
            <button
              type="button"
              data-testid="agent-mode-custom"
              className={mode === "custom" ? "" : "ghost"}
              onClick={() => setMode("custom")}
            >
              {t("agent.mode.custom")}
            </button>
          </div>
        </div>

        {actionError && (
          <p className="error small" role="alert">
            {actionError}
          </p>
        )}

        {mode === "template" ? (
          <div
            data-testid="agent-template-grid"
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
              gap: "0.55rem",
              marginBottom: "0.75rem",
            }}
          >
            {templates.map((tpl) => {
              const active = selectedTemplate?.id === tpl.id;
              return (
                <div
                  key={tpl.id}
                  role="button"
                  tabIndex={0}
                  data-testid={`agent-tpl-${tpl.id}`}
                  className={`card ${active ? "selected" : ""}`}
                  style={{ margin: 0, cursor: "pointer" }}
                  onClick={() => selectTemplate(tpl)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectTemplate(tpl);
                    }
                  }}
                >
                  <strong style={{ display: "flex", alignItems: "center", gap: "0.35rem", flexWrap: "wrap" }}>
                    <span>{t(tpl.title_key as never)}</span>
                    {tpl.is_null_control && (
                      <span className="badge badge-control">{t("agent.null_badge")}</span>
                    )}
                  </strong>
                  <span className="small">{t(tpl.description_key as never)}</span>
                  <small className="muted">
                    {t("agent.null_label")}: {t(tpl.null_hypothesis_key as never)}
                  </small>
                  <div className="small mono muted" style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginTop: "0.2rem" }}>
                    <span className="badge">{metricLabel(tpl.primary_metric, t)}</span>
                    <span className="badge">{t(`agent.direction.${tpl.expected_direction}` as never)}</span>
                    <span>
                      {t("agent.default_plan")
                        .replace("{seeds}", String(tpl.default_seeds.length))
                        .replace("{horizon}", String(tpl.default_horizon))}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div
            data-testid="agent-custom-form"
            className="grid2"
            style={{ gap: "0.6rem", marginBottom: "0.75rem" }}
          >
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.custom.title")}</span>
              <input
                type="text"
                data-testid="agent-custom-title"
                placeholder={t("agent.custom.title_placeholder")}
                value={customTitle}
                onChange={(e) => setCustomTitle(e.target.value)}
                maxLength={120}
              />
            </label>
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.direction_label")}</span>
              <select
                data-testid="agent-custom-direction"
                value={customDirection}
                onChange={(e) => setCustomDirection(e.target.value as ResearchDirection)}
              >
                <option value="greater">{t("agent.direction.greater")}</option>
                <option value="less">{t("agent.direction.less")}</option>
                <option value="two_sided">{t("agent.direction.two_sided")}</option>
              </select>
            </label>
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.custom.treatment")}</span>
              <select
                data-testid="agent-custom-treatment"
                value={treatmentPreset?.id ?? treatmentPresetId}
                onChange={(e) => setTreatmentPresetId(e.target.value)}
              >
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {t(p.title_key as never)}
                  </option>
                ))}
              </select>
            </label>
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.custom.control")}</span>
              <select
                data-testid="agent-custom-control"
                value={controlPresetId}
                onChange={(e) => setControlPresetId(e.target.value)}
              >
                {compatibleControls.map((p) => (
                  <option key={p.id} value={p.id}>
                    {t(p.title_key as never)}
                  </option>
                ))}
              </select>
            </label>
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.custom.metric")}</span>
              <select
                data-testid="agent-custom-metric"
                value={customMetric}
                onChange={(e) => setCustomMetric(e.target.value)}
              >
                {availableMetrics.map((m) => (
                  <option key={m} value={m}>
                    {metricLabel(m, t)}
                  </option>
                ))}
              </select>
            </label>
            {substrateInterventions.length > 1 && (
              <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
                <span>{t("agent.custom.intervention")}</span>
                <select
                  data-testid="agent-custom-intervention"
                  value={customIntervention}
                  onChange={(e) => setCustomIntervention(e.target.value)}
                >
                  {substrateInterventions.map((opt) => {
                    const tr = t(opt.labelKey as never);
                    return (
                      <option key={opt.value} value={opt.value}>
                        {tr !== opt.labelKey ? tr : opt.value}
                      </option>
                    );
                  })}
                </select>
              </label>
            )}
          </div>
        )}

        {/* Budget & Launch bar */}
        <div
          style={{
            padding: "0.65rem 0.8rem",
            borderRadius: "8px",
            background: "rgba(15, 23, 42, 0.22)",
            border: "1px solid var(--border)",
          }}
        >
          <div className="small muted" style={{ marginBottom: "0.45rem", fontWeight: 600 }}>
            {t("agent.budget.heading")}
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
              gap: "0.6rem",
              alignItems: "end",
            }}
          >
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.budget.seed_count")}</span>
              <input
                type="number"
                data-testid="agent-budget-seeds"
                min={2}
                max={8}
                step={1}
                value={seedCount}
                onChange={(e) => setSeedCount(Number(e.target.value))}
              />
            </label>
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.budget.horizon")}</span>
              <input
                type="number"
                data-testid="agent-budget-horizon"
                min={20}
                max={1000}
                step={10}
                value={horizonTicks}
                onChange={(e) => setHorizonTicks(Number(e.target.value))}
              />
            </label>
            <label className="small" style={{ display: "grid", gap: "0.2rem" }}>
              <span>{t("agent.budget.walltime")}</span>
              <input
                type="number"
                data-testid="agent-budget-walltime"
                min={10}
                max={1800}
                step={10}
                value={maxWalltime}
                onChange={(e) => setMaxWalltime(Number(e.target.value))}
              />
            </label>
            <label className="inline small" style={{ paddingBottom: "0.35rem" }}>
              <input
                type="checkbox"
                data-testid="agent-budget-causal"
                disabled={!hasCausalIntervention}
                checked={includeCausal && hasCausalIntervention}
                onChange={(e) => setIncludeCausal(e.target.checked)}
              />
              <span>
                {t("agent.budget.causal")}
                {!hasCausalIntervention && (
                  <span className="muted" style={{ display: "block", fontSize: "0.72rem" }}>
                    {t("agent.budget.causal_unavailable")}
                  </span>
                )}
              </span>
            </label>
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.6rem",
              marginTop: "0.6rem",
            }}
          >
            <span className="small mono muted">
              {t("agent.budget.planned_trials")
                .replace("{trials}", String(plannedTrials))
                .replace("{seeds}", generatedSeeds.join(", "))}
            </span>
            <button
              type="button"
              className="primary"
              data-testid="agent-launch-btn"
              disabled={busy || (mode === "template" && !selectedTemplate)}
              onClick={() => void launchCampaign()}
            >
              {busy ? t("agent.launching") : t("agent.launch")}
            </button>
          </div>
        </div>
      </div>

      {/* Live Campaign List & Detail Viewer */}
      <div
        className="grid2"
        style={{ gridTemplateColumns: "minmax(270px, 360px) 1fr", alignItems: "start", gap: "0.85rem" }}
      >
        <div className="panel" data-testid="agent-campaign-list" style={{ margin: 0 }}>
          <div className="lab-head" style={{ marginBottom: "0.5rem" }}>
            <h4 style={{ margin: 0 }}>
              {t("agent.campaigns.title")} ({campaigns.length})
            </h4>
            <button type="button" className="small ghost" onClick={() => void campaignsQ.refetch()}>
              ↻
            </button>
          </div>
          {campaigns.length === 0 ? (
            <p className="muted small">{t("agent.campaigns.empty")}</p>
          ) : (
            <ul style={{ listStyle: "none", padding: 0, margin: 0, display: "grid", gap: "0.45rem" }}>
              {campaigns.map((c) => {
                const selected = selectedCampaignId === c.id;
                const pct = progressPct(c);
                return (
                  <li
                    key={c.id}
                    data-testid={`agent-campaign-${c.id}`}
                    className={`card ${selected ? "selected" : ""}`}
                    style={{ margin: 0, padding: "0.55rem 0.65rem", cursor: "pointer" }}
                    onClick={() => setSelectedCampaignId(c.id)}
                  >
                    <div style={{ fontWeight: 600, marginBottom: "0.25rem" }}>
                      {(() => {
                        if (c.template_id && c.title === c.template_id) {
                          const key = `agent.tpl.${c.template_id}.title`;
                          const label = t(key as never);
                          if (label && label !== key) return label;
                        }
                        return c.title;
                      })()}
                    </div>
                    <div style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap", alignItems: "center", marginBottom: "0.3rem" }}>
                      <span className="badge" style={statusBadgeStyle(c.status)}>
                        {t(`agent.status.${c.status}` as never)}
                      </span>
                      {c.verdict && (
                        <span className="badge" style={verdictBadgeStyle(c.verdict)}>
                          {t(`agent.verdict.${c.verdict}` as never)}
                        </span>
                      )}
                      {c.evidence_level && <span className="badge badge-quick">{c.evidence_level}</span>}
                    </div>
                    <div
                      style={{
                        height: "6px",
                        borderRadius: "3px",
                        background: "rgba(148, 163, 184, 0.22)",
                        overflow: "hidden",
                        marginBottom: "0.25rem",
                      }}
                    >
                      <div
                        style={{
                          width: `${pct}%`,
                          height: "100%",
                          background: isActiveStatus(c.status) ? "#3b82f6" : "#10b981",
                          transition: "width 0.25s ease",
                        }}
                      />
                    </div>
                    <div
                      className="small mono muted"
                      style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem" }}
                    >
                      <span>
                        {c.progress_done} / {c.progress_total} ({pct}%)
                      </span>
                      <span style={{ display: "flex", gap: "0.4rem", alignItems: "center" }}>
                        {isActiveStatus(c.status) && (
                          <button
                            type="button"
                            className="small"
                            data-testid={`agent-cancel-${c.id}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              void cancelCampaign(c.id);
                            }}
                          >
                            {t("agent.cancel")}
                          </button>
                        )}
                        {c.discovery_id && (
                          <a
                            href={`#/discoveries/${c.discovery_id}`}
                            onClick={(e) => e.stopPropagation()}
                            data-testid={`agent-discovery-link-${c.id}`}
                          >
                            {t("agent.open_discovery")} →
                          </a>
                        )}
                      </span>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="panel" data-testid="agent-campaign-detail" style={{ margin: 0 }}>
          {!detail ? (
            <p className="muted small">{t("agent.detail.empty")}</p>
          ) : (
            <>
              <div className="lab-head" style={{ marginBottom: "0.6rem" }}>
                <div>
                  <h3 style={{ margin: "0 0 0.25rem" }}>
                    {(() => {
                      if (detail.template_id && detail.title === detail.template_id) {
                        const key = `agent.tpl.${detail.template_id}.title`;
                        const label = t(key as never);
                        if (label && label !== key) return label;
                      }
                      return detail.title;
                    })()}
                  </h3>
                  <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", alignItems: "center" }}>
                    <span className="badge" data-testid="agent-detail-status" style={statusBadgeStyle(detail.status)}>
                      {t(`agent.status.${detail.status}` as never)}
                    </span>
                    {detail.verdict && (
                      <span
                        className="badge"
                        data-testid="agent-detail-verdict"
                        style={verdictBadgeStyle(detail.verdict)}
                      >
                        {t(`agent.verdict.${detail.verdict}` as never)}
                      </span>
                    )}
                    {detail.evidence_level && (
                      <span className="badge badge-quick" data-testid="agent-detail-evidence">
                        {detail.evidence_level}
                      </span>
                    )}
                    <span className="small mono muted">
                      {detail.progress_done} / {detail.progress_total}
                    </span>
                  </div>
                </div>
                <div className="toolbar">
                  {isActiveStatus(detail.status) && (
                    <button
                      type="button"
                      data-testid="agent-detail-cancel"
                      onClick={() => void cancelCampaign(detail.id)}
                    >
                      {t("agent.cancel")}
                    </button>
                  )}
                  {detail.discovery_id && (
                    <a
                      href={`#/discoveries/${detail.discovery_id}`}
                      data-testid="agent-detail-discovery-link"
                      className="badge badge-quick"
                      style={{ textDecoration: "none", padding: "0.35rem 0.65rem" }}
                    >
                      {t("agent.open_discovery")} →
                    </a>
                  )}
                </div>
              </div>

              {detail.error && (
                <p className="error small" role="alert">
                  {detail.error}
                </p>
              )}

              {/* Paired-Seed Slope Chart & Conservation Gate */}
              {detail.trials.length > 0 && (() => {
                const pairs = deriveSeedPairs(detail);
                const pairedCount =
                  typeof detail.report?.paired_count === "number"
                    ? detail.report.paired_count
                    : pairs.filter((p) => p.treatment !== null && p.control !== null).length;
                const missingCount =
                  (detail.report?.missing_treatment_seeds?.length ?? 0) +
                  (detail.report?.missing_control_seeds?.length ?? 0);
                const effResidual =
                  typeof detail.report?.max_conservation_residual === "number"
                    ? detail.report.max_conservation_residual
                    : maxResidual;
                const conservationOk =
                  typeof detail.report?.conservation_ok === "boolean"
                    ? detail.report.conservation_ok
                    : effResidual === null || effResidual <= 1e-6;
                return (
                  <PairedSeedSlopeChart
                    pairs={pairs}
                    pairedCount={pairedCount}
                    missingCount={missingCount}
                    conservationOk={conservationOk}
                    maxResidual={effResidual}
                  />
                );
              })()}

              {/* Statistical comparison cards */}
              {(detail.report?.stats?.treatment_vs_control || detail.report?.stats?.treatment_vs_intervention) && (
                <div style={{ marginBottom: "0.85rem" }} data-testid="agent-stats-cards">
                  <h4 style={{ margin: "0 0 0.45rem" }}>{t("agent.detail.stats_title")}</h4>
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
                      gap: "0.6rem",
                    }}
                  >
                    {detail.report.stats.treatment_vs_control && (
                      <ComparisonStatCard
                        title={t("agent.detail.vs_control")}
                        stats={detail.report.stats.treatment_vs_control}
                        treatmentFallback={treatmentArmSummary}
                        referenceFallback={controlArmSummary}
                        conservationResidual={maxResidual}
                      />
                    )}
                    {detail.report.stats.treatment_vs_intervention && (
                      <ComparisonStatCard
                        title={t("agent.detail.vs_intervention")}
                        stats={detail.report.stats.treatment_vs_intervention}
                        treatmentFallback={treatmentArmSummary}
                        referenceFallback={interventionArmSummary}
                        conservationResidual={maxResidual}
                      />
                    )}
                  </div>
                </div>
              )}

              {/* Per-seed Trial Table */}
              {detail.trials.length > 0 && (
                <div style={{ marginBottom: "0.85rem" }}>
                  <h4 style={{ margin: "0 0 0.4rem" }}>{t("agent.detail.trials_title")}</h4>
                  <div className="table-wrap">
                    <table className="table small mono" data-testid="agent-trials-table">
                      <thead>
                        <tr>
                          <th>{t("agent.col.seed")}</th>
                          <th>{t("agent.col.arm")}</th>
                          <th>{t("agent.col.status")}</th>
                          <th>{t("agent.col.primary")}</th>
                          <th>{t("agent.col.residual")}</th>
                          <th>{t("agent.col.elapsed")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.trials.map((tr) => (
                          <tr key={tr.id}>
                            <td>{tr.seed}</td>
                            <td>
                              {t(`agent.arm.${tr.arm}` as never)}
                              {tr.intervention_tick !== null ? ` (@t=${tr.intervention_tick})` : ""}
                            </td>
                            <td>
                              {(() => {
                                const k = `agent.status.${tr.status}`;
                                const label = t(k);
                                return label !== k ? label : tr.status;
                              })()}
                            </td>
                            <td>
                              {typeof tr.primary_value === "number" && Number.isFinite(tr.primary_value)
                                ? tr.primary_value.toFixed(4)
                                : "—"}
                            </td>
                            <td>{fmtResidual(tr.conservation_residual)}</td>
                            <td>
                              {typeof tr.elapsed_seconds === "number" && Number.isFinite(tr.elapsed_seconds)
                                ? `${tr.elapsed_seconds.toFixed(2)}s`
                                : "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Structured Scientific Report (localized via report_i18n[lang] with graceful fallback) */}
              {detail.report && (() => {
                const loc = detail.report.report_i18n?.[lang];
                const summaryText = loc?.summary ?? "";
                const observations = loc?.observations?.length ? loc.observations : (detail.report.observations ?? []);
                const limitations = loc?.limitations?.length ? loc.limitations : (detail.report.limitations ?? []);
                const nextExperiment = loc?.next_experiment || detail.report.next_experiment || "";
                if (!summaryText && observations.length === 0 && limitations.length === 0 && !nextExperiment) {
                  return null;
                }
                const summaryLabel =
                  t("agent.report.summary") !== "agent.report.summary" ? t("agent.report.summary") : "Summary";
                return (
                  <div
                    data-testid="agent-report"
                    style={{
                      padding: "0.7rem 0.85rem",
                      borderRadius: "8px",
                      background: "rgba(15, 23, 42, 0.2)",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <h4 style={{ margin: "0 0 0.5rem" }}>{t("agent.report.title")}</h4>

                    {summaryText && (
                      <div style={{ marginBottom: "0.55rem" }} data-testid="agent-report-summary">
                        <div className="small" style={{ fontWeight: 600, marginBottom: "0.2rem" }}>
                          {summaryLabel}
                        </div>
                        <p className="small" style={{ margin: 0 }}>
                          {summaryText}
                        </p>
                      </div>
                    )}

                    {observations.length > 0 && (
                      <div style={{ marginBottom: "0.55rem" }}>
                        <div className="small" style={{ fontWeight: 600, marginBottom: "0.2rem" }}>
                          {t("agent.report.observations")}
                        </div>
                        <ul className="small" style={{ margin: 0, paddingLeft: "1.2rem" }}>
                          {observations.map((obs, idx) => (
                            <li key={idx}>{obs}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {detail.report.hypothesis && Object.keys(detail.report.hypothesis).length > 0 && (() => {
                      const rows = formatHypothesisRows(detail.report.hypothesis, t);
                      if (rows.length === 0) return null;
                      return (
                        <div style={{ marginBottom: "0.55rem" }}>
                          <div className="small" style={{ fontWeight: 600, marginBottom: "0.2rem" }}>
                            {t("agent.report.hypothesis")}
                          </div>
                          <dl className="stats small" style={{ margin: 0 }}>
                            {rows.map((row) => (
                              <div key={row.key} className="contents">
                                <dt className="muted">{row.label}</dt>
                                <dd>{row.value}</dd>
                              </div>
                            ))}
                          </dl>
                        </div>
                      );
                    })()}

                    {limitations.length > 0 && (
                      <div style={{ marginBottom: "0.55rem" }}>
                        <div className="small" style={{ fontWeight: 600, marginBottom: "0.2rem" }}>
                          {t("agent.report.limitations")}
                        </div>
                        <ul className="small muted" style={{ margin: 0, paddingLeft: "1.2rem" }}>
                          {limitations.map((lim, idx) => (
                            <li key={idx}>{lim}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {nextExperiment && (
                      <div>
                        <div className="small" style={{ fontWeight: 600, marginBottom: "0.2rem" }}>
                          {t("agent.report.next")}
                        </div>
                        <p className="small" style={{ margin: 0 }}>
                          {nextExperiment}
                        </p>
                      </div>
                    )}
                  </div>
                );
              })()}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
