// Civilization World live monitor: Era & Climate banner, Infrastructure/Ruin KPIs,
// live causal intervention controls, and automatic World Chronicle timeline.
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  api,
  ApiError,
  type CivilizationBrainInfo,
  type CivilizationChronicleEvent,
  type CivilizationClimateInfo,
  type CivilizationNorms,
  type CivilizationSocialInfo,
} from "../lib/api";
import { useT } from "../i18n";

const CLIMATE_STYLES: Record<string, { bg: string; border: string; icon: string }> = {
  temperate: { bg: "rgba(34, 197, 94, 0.12)", border: "#22c55e", icon: "🌿" },
  abundance: { bg: "rgba(16, 185, 129, 0.16)", border: "#10b981", icon: "🌾" },
  drought: { bg: "rgba(249, 115, 22, 0.16)", border: "#f97316", icon: "☀️" },
  ice_age: { bg: "rgba(56, 189, 248, 0.16)", border: "#38bdf8", icon: "❄️" },
  mineral_surge: { bg: "rgba(168, 85, 247, 0.16)", border: "#a855f7", icon: "💎" },
};

const EVENT_ICONS: Record<string, string> = {
  era_started: "🌅",
  climate_shift: "🌦️",
  settlement_founded: "🏛️",
  tech_breakthrough: "⚡",
  ruin_formed: "🏚️",
  ruin_rediscovered: "🧭",
  collapse: "📉",
  wiring_shifted: "🧠",
  polity_emerged: "🛡️",
  polity_split: "🔱",
  polity_dissolved: "🌫️",
  norms_abolished: "📜",
  symbols_shuffled: "🎨",
  ruin_inscriptions_erased: "🪨",
};

const NORM_ITEMS: ReadonlyArray<{
  key: keyof CivilizationNorms;
  labelKey: string;
  color: string;
}> = [
  { key: "sharing", labelKey: "civ.social.norm.sharing", color: "#10b981" },
  { key: "civic", labelKey: "civ.social.norm.civic", color: "#38bdf8" },
  { key: "trust", labelKey: "civ.social.norm.trust", color: "#a855f7" },
  { key: "sanction", labelKey: "civ.social.norm.sanction", color: "#f59e0b" },
];

const ROLE_BAR_COLORS: Record<string, string> = {
  sensory: "#38bdf8",
  kc: "#a855f7",
  inhibitory: "#f43f5e",
  mbon: "#10b981",
  dan: "#f59e0b",
  interneuron: "#8b5cf6",
  command: "#10b981",
  motor: "#f97316",
  hidden: "#64748b",
};

function formatChronicleEvent(
  ev: CivilizationChronicleEvent,
  t: (k: string) => string,
): string {
  const d = ev.detail ?? {};
  const climateLabel = (key: unknown) => {
    const s = String(key ?? "temperate");
    const tr = t(`civ.climate.${s}`);
    return tr !== `civ.climate.${s}` ? tr : s;
  };
  const structLabel = (key: unknown) => {
    const s = String(key ?? "workshop");
    const tr = t(`civ.struct.${s}`);
    return tr !== `civ.struct.${s}` ? tr : s;
  };
  const wiringStateLabel = d.shuffled
    ? t("civ.event.wiring_state.shuffled")
    : t("civ.event.wiring_state.intact");
  const normsStateLabel = d.norms_enabled
    ? t("civ.event.norms_state.enabled")
    : t("civ.event.norms_state.disabled");
  const tpl = t(`civ.event.${ev.kind}`);
  if (tpl === `civ.event.${ev.kind}`) return ev.kind;
  return tpl
    .replace("{population}", String(d.population ?? 0))
    .replace("{climate}", climateLabel(d.climate))
    .replace("{from}", climateLabel(d.from))
    .replace("{to}", climateLabel(d.to))
    .replace("{structures}", String(d.structures ?? 0))
    .replace("{depth}", String(d.depth ?? 0))
    .replace("{efficiency}", String(d.efficiency ?? 0))
    .replace("{kind}", structLabel(d.kind ?? d.original_kind))
    .replace("{sealed_skills}", String(d.sealed_skills ?? d.skills ?? 0))
    .replace("{origin_era}", String(d.origin_era ?? d.from_era ?? 1))
    .replace("{peak}", String(d.peak ?? d.peak_population ?? 0))
    .replace("{remaining}", String(d.remaining ?? d.remaining_population ?? 0))
    .replace("{state}", wiringStateLabel)
    .replace("{id}", String(d.polity_id ?? 0))
    .replace("{parent}", String(d.parent_polity_id ?? 0))
    .replace("{child}", String(d.child_polity_id ?? 0))
    .replace("{members}", String(d.members ?? 0))
    .replace("{ticks}", String(d.age_ticks ?? 0))
    .replace("{count}", String(d.cleared_agents ?? d.agents_shuffled ?? d.ruins_affected ?? d.erased_ruins ?? d.ruins ?? d.count ?? 0))
    .replace("{norms_state}", normsStateLabel);
}

export function CivilizationPanel({
  runId,
  tick,
  live,
  onIntervene,
  onFocusWorld,
}: {
  runId: string;
  tick: number;
  live: boolean;
  onIntervene: (kind: string, payload: Record<string, unknown>) => void;
  onFocusWorld?: (x: number, y: number) => void;
}) {
  const t = useT();
  const tr = (key: string, fallback: string) => {
    const v = t(key);
    return v !== key ? v : fallback;
  };
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [climateChoice, setClimateChoice] = useState<string>("ice_age");

  const q = useQuery({
    queryKey: ["civ-overview", runId],
    queryFn: () => api.inspectCivilization(runId),
    refetchInterval: autoRefresh && live ? 2000 : false,
  });

  const { refetch } = q;
  const lastRefetchRef = useRef<{ tick: number; at: number }>({ tick: -1, at: 0 });
  useEffect(() => {
    if (!autoRefresh) return;
    if (tick === lastRefetchRef.current.tick) return;
    const now = Date.now();
    if (lastRefetchRef.current.tick < 0) {
      lastRefetchRef.current = { tick, at: now };
      return;
    }
    if (now - lastRefetchRef.current.at >= 900) {
      lastRefetchRef.current = { tick, at: now };
      void refetch();
    }
  }, [tick, autoRefresh, refetch]);

  const data = q.data;
  const climate: CivilizationClimateInfo | undefined = data?.climate;
  const brain: CivilizationBrainInfo | undefined = data?.brain;
  const social: CivilizationSocialInfo | undefined = data?.social;
  const summary = data?.summary;
  const chronicle = data?.chronicle ?? [];
  const isConnectome = brain !== undefined && brain.controller_kind !== "mlp";
  const hasSocial = Boolean(
    social && (social.polities_enabled || social.norms_enabled || social.symbols_enabled),
  );
  const brainModeLabel = !brain
    ? ""
    : brain.controller_kind === "mlp"
      ? t("civ.brain.mode.mlp")
      : brain.shuffled
        ? t("civ.brain.mode.shuffled")
        : brain.connectome_source === "celegans_command"
          ? t("civ.brain.mode.worm")
          : t("civ.brain.mode.fly");
  const maxResidual = data?.ledger_residuals
    ? Math.max(0, ...Object.values(data.ledger_residuals))
    : 0;
  const style = CLIMATE_STYLES[climate?.epoch ?? "temperate"] ?? CLIMATE_STYLES.temperate;

  const fireAndRefresh = (kind: string, payload: Record<string, unknown>) => {
    onIntervene(kind, payload);
    window.setTimeout(() => void refetch(), 350);
  };

  return (
    <section className="panel" data-testid="civilization-panel">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          flexWrap: "wrap",
          marginBottom: "0.75rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
          <h3 style={{ margin: 0 }}>{t("civ.panel.title")}</h3>
          {summary && (
            <span className="badge" data-testid="civ-era-badge">
              {t("civ.panel.era").replace("{era}", String(summary.era))}
            </span>
          )}
          {maxResidual < 1e-5 && data && (
            <span className="badge badge-quick" title={`residual=${maxResidual.toExponential(1)}`}>
              ✓ {t("civ.panel.conservation_ok")}
            </span>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <label className="inline small">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
            />
            {t("civ.panel.auto_refresh")}
          </label>
          <button type="button" onClick={() => void refetch()}>
            ↻ {t("civ.panel.refresh")}
          </button>
        </div>
      </div>

      {q.isError && (
        <p className="error small">
          {q.error instanceof ApiError ? q.error.message : String(q.error)}
        </p>
      )}

      {climate && (
        <div
          data-testid="civ-climate-banner"
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "0.75rem",
            padding: "0.6rem 0.85rem",
            borderRadius: "8px",
            background: style.bg,
            border: `1px solid ${style.border}`,
            marginBottom: "0.75rem",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <span style={{ fontSize: "1.25rem" }}>{style.icon}</span>
            <strong>{t(`civ.climate.${climate.epoch}`)}</strong>
            {climate.override && (
              <span className="badge badge-control">{t("civ.climate.override_badge")}</span>
            )}
          </div>
          <div className="small mono" style={{ display: "flex", gap: "1rem", flexWrap: "wrap" }}>
            <span>
              {t("civ.climate.fertility")} ×{climate.fertility_mult.toFixed(2)}
            </span>
            <span>
              {t("civ.climate.metabolism")} ×{climate.metabolism_mult.toFixed(2)}
            </span>
            <span>
              {t("civ.climate.minerals")} ×{climate.mineral_mult.toFixed(2)}
            </span>
          </div>
        </div>
      )}

      {summary && (
        <div
          data-testid="civ-kpi-strip"
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))",
            gap: "0.5rem",
            marginBottom: "0.85rem",
          }}
        >
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.population")}</div>
            <strong className="mono">{summary.population}</strong>
          </div>
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.roads")}</div>
            <strong className="mono">{(summary.road_coverage * 100).toFixed(1)}%</strong>
          </div>
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.structures")}</div>
            <strong className="mono">
              {summary.structures} ({summary.granaries}/{summary.workshops}/{summary.libraries})
            </strong>
          </div>
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.ruins")}</div>
            <strong className="mono">{summary.ruins}</strong>
          </div>
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.rediscoveries")}</div>
            <strong className="mono">
              {summary.ruin_rediscoveries} / {summary.ruin_excavations}
            </strong>
          </div>
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.trades")}</div>
            <strong className="mono">{summary.trade_count}</strong>
          </div>
          <div className="panel" style={{ padding: "0.45rem 0.65rem", margin: 0 }}>
            <div className="muted small">{t("civ.kpi.depth")}</div>
            <strong className="mono">{summary.best_depth}</strong>
          </div>
        </div>
      )}

      {brain && isConnectome && (
        <div
          data-testid="civ-brain-monitor"
          style={{
            padding: "0.65rem 0.85rem",
            borderRadius: "8px",
            background: brain.shuffled
              ? "rgba(244, 63, 94, 0.08)"
              : "rgba(99, 102, 241, 0.09)",
            border: `1px solid ${brain.shuffled ? "rgba(244, 63, 94, 0.45)" : "rgba(99, 102, 241, 0.4)"}`,
            marginBottom: "0.85rem",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.5rem",
              marginBottom: "0.5rem",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
              <span>🧠</span>
              <strong>{t("civ.brain.title")}</strong>
              <span className={`badge ${brain.shuffled ? "badge-control" : "badge-quick"}`}>
                {brainModeLabel}
              </span>
              <span className="small muted mono">
                {t("civ.brain.synapses_chem").replace("{n}", String(brain.chem_edge_count))}
                {brain.gap_edge_count > 0 &&
                  ` · ${t("civ.brain.synapses_gap").replace("{n}", String(brain.gap_edge_count))}`}
              </span>
            </div>
            <div className="small mono" style={{ display: "flex", gap: "0.85rem", flexWrap: "wrap" }}>
              <span>
                {t("civ.brain.activity")} {brain.mean_activity.toFixed(3)}
              </span>
              <span>
                {t("civ.brain.synchrony")} {brain.synchrony.toFixed(3)}
              </span>
              <span>
                {t("civ.brain.plasticity")} {brain.plasticity_norm.toFixed(3)}
              </span>
            </div>
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(56px, 1fr))",
              gap: "0.3rem",
            }}
          >
            {brain.neuron_names.map((nName, idx) => {
              const v = brain.per_neuron_mean[idx] ?? 0;
              const role = brain.neuron_roles[idx] ?? "hidden";
              const barColor = ROLE_BAR_COLORS[role] ?? "#64748b";
              const pct = Math.min(100, Math.round(Math.abs(v) * 100));
              return (
                <div
                  key={`${nName}-${idx}`}
                  style={{
                    padding: "0.25rem 0.3rem",
                    borderRadius: "5px",
                    background: "rgba(15, 23, 42, 0.25)",
                    textAlign: "center",
                  }}
                  title={`${nName} (${role}): ${v.toFixed(4)}`}
                >
                  <div
                    className="mono"
                    style={{ fontSize: "0.68rem", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}
                  >
                    {nName}
                  </div>
                  <div
                    style={{
                      height: "6px",
                      borderRadius: "3px",
                      background: "rgba(148, 163, 184, 0.2)",
                      margin: "0.2rem 0",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${pct}%`,
                        height: "100%",
                        background: barColor,
                        opacity: v >= 0 ? 0.95 : 0.55,
                      }}
                    />
                  </div>
                  <div className="mono muted" style={{ fontSize: "0.65rem" }}>
                    {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {hasSocial && social && (
        <div
          data-testid="civ-social-monitor"
          style={{
            padding: "0.65rem 0.85rem",
            borderRadius: "8px",
            background: social.norms_enabled
              ? "rgba(16, 185, 129, 0.08)"
              : "rgba(244, 63, 94, 0.08)",
            border: `1px solid ${social.norms_enabled ? "rgba(16, 185, 129, 0.4)" : "rgba(244, 63, 94, 0.45)"}`,
            marginBottom: "0.85rem",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.5rem",
              marginBottom: "0.55rem",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
              <span>🛡️</span>
              <strong>{t("civ.social.title")}</strong>
              <span className={`badge ${social.norms_enabled ? "badge-quick" : "badge-control"}`}>
                {social.norms_enabled ? t("civ.social.norms_on") : t("civ.social.norms_off")}
              </span>
              {social.symbols_enabled && (
                <span className="badge">{t("civ.social.symbols_on")}</span>
              )}
            </div>
            <div
              className="small mono"
              data-testid="civ-social-kpis"
              style={{ display: "flex", gap: "0.85rem", flexWrap: "wrap" }}
            >
              <span>
                {t("civ.social.polity_count")} <strong>{social.polity_count}</strong>
              </span>
              <span>
                {t("civ.social.largest_share")}{" "}
                <strong>{(social.largest_polity_share * 100).toFixed(1)}%</strong>
              </span>
              <span>
                {t("civ.social.polarization")}{" "}
                <strong>{social.cultural_polarization.toFixed(3)}</strong>
              </span>
              <span>
                {t("civ.social.transfers")} <strong>{social.altruistic_transfers}</strong>
              </span>
              <span>
                {t("civ.social.sanctions")} <strong>{social.sanction_events}</strong>
              </span>
            </div>
          </div>

          <div
            data-testid="civ-social-norms-strip"
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))",
              gap: "0.45rem",
              marginBottom: "0.65rem",
            }}
          >
            {NORM_ITEMS.map((item) => {
              const val = social.mean_norms[item.key] ?? 0;
              const pct = Math.max(0, Math.min(100, Math.round(val * 100)));
              return (
                <div
                  key={item.key}
                  style={{
                    padding: "0.35rem 0.5rem",
                    borderRadius: "6px",
                    background: "rgba(15, 23, 42, 0.25)",
                  }}
                >
                  <div
                    className="small"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "baseline",
                      gap: "0.35rem",
                    }}
                  >
                    <span>{t(item.labelKey)}</span>
                    <strong className="mono">{val.toFixed(2)}</strong>
                  </div>
                  <div
                    style={{
                      height: "6px",
                      borderRadius: "3px",
                      background: "rgba(148, 163, 184, 0.2)",
                      marginTop: "0.25rem",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${pct}%`,
                        height: "100%",
                        background: item.color,
                        opacity: social.norms_enabled ? 0.95 : 0.4,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div data-testid="civ-social-polities">
            <div className="small muted" style={{ marginBottom: "0.35rem" }}>
              {t("civ.social.polities_heading")} ({social.polities.length})
            </div>
            {social.polities.length === 0 ? (
              <p className="muted small" style={{ margin: 0 }}>
                {t("civ.social.no_polities")}
              </p>
            ) : (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
                  gap: "0.45rem",
                }}
              >
                {social.polities.map((polity) => (
                  <div
                    key={polity.polity_id}
                    data-testid={`civ-polity-card-${polity.polity_id}`}
                    role={onFocusWorld ? "button" : undefined}
                    tabIndex={onFocusWorld ? 0 : undefined}
                    title={onFocusWorld ? tr("civ.camera.glide_hint", "クリックで3Dカメラを移動") : undefined}
                    onClick={() => onFocusWorld?.(polity.centroid_x, polity.centroid_y)}
                    onKeyDown={(e) => {
                      if (onFocusWorld && (e.key === "Enter" || e.key === " ")) {
                        e.preventDefault();
                        onFocusWorld(polity.centroid_x, polity.centroid_y);
                      }
                    }}
                    style={{
                      padding: "0.45rem 0.55rem",
                      borderRadius: "6px",
                      background: "rgba(15, 23, 42, 0.28)",
                      border: `1px solid ${polity.emblem_hex}66`,
                      cursor: onFocusWorld ? "pointer" : "default",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: "0.4rem",
                        marginBottom: "0.3rem",
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
                        <span
                          style={{
                            display: "inline-block",
                            width: "12px",
                            height: "12px",
                            borderRadius: "3px",
                            background: polity.emblem_hex,
                            border: "1px solid rgba(255, 255, 255, 0.4)",
                            flexShrink: 0,
                          }}
                          title={polity.emblem_hex}
                        />
                        <strong className="small">
                          {t("civ.social.polity_label").replace("{id}", String(polity.polity_id))}
                        </strong>
                      </div>
                      <span className="small mono muted">
                        {t("civ.social.members").replace("{n}", String(polity.member_count))} · (
                        {polity.centroid_x.toFixed(0)}, {polity.centroid_y.toFixed(0)})
                      </span>
                    </div>
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
                        gap: "0.25rem",
                      }}
                    >
                      {NORM_ITEMS.map((item) => {
                        const v = polity.mean_norms[item.key] ?? 0;
                        const pct = Math.max(0, Math.min(100, Math.round(v * 100)));
                        return (
                          <div
                            key={item.key}
                            title={`${t(item.labelKey)}: ${v.toFixed(3)}`}
                            style={{ textAlign: "center" }}
                          >
                            <div
                              className="muted"
                              style={{
                                fontSize: "0.62rem",
                                whiteSpace: "nowrap",
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                              }}
                            >
                              {t(item.labelKey)}
                            </div>
                            <div
                              style={{
                                height: "4px",
                                borderRadius: "2px",
                                background: "rgba(148, 163, 184, 0.2)",
                                margin: "0.15rem 0",
                                overflow: "hidden",
                              }}
                            >
                              <div
                                style={{
                                  width: `${pct}%`,
                                  height: "100%",
                                  background: item.color,
                                }}
                              />
                            </div>
                            <div className="mono muted" style={{ fontSize: "0.62rem" }}>
                              {v.toFixed(2)}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      <div style={{ marginBottom: "0.85rem" }}>
        <div className="small muted" style={{ marginBottom: "0.35rem" }}>
          {t("civ.act.title")}
        </div>
        <div className="toolbar" role="group" data-testid="civ-intervention-bar">
          <select
            aria-label={t("form.civ.climate_mode")}
            value={climateChoice}
            onChange={(e) => setClimateChoice(e.target.value)}
            disabled={!live}
          >
            <option value="abundance">{t("civ.climate.abundance")}</option>
            <option value="temperate">{t("civ.climate.temperate")}</option>
            <option value="drought">{t("civ.climate.drought")}</option>
            <option value="ice_age">{t("civ.climate.ice_age")}</option>
            <option value="mineral_surge">{t("civ.climate.mineral_surge")}</option>
            <option value="auto">{t("civ.act.climate_auto")}</option>
          </select>
          <button
            type="button"
            data-testid="civ-btn-climate"
            disabled={!live}
            onClick={() =>
              fireAndRefresh("trigger_climate_shift", {
                epoch: climateChoice,
              })
            }
          >
            🌦️ {t("civ.act.trigger_climate")}
          </button>
          <button
            type="button"
            data-testid="civ-btn-migrants"
            disabled={!live}
            onClick={() => fireAndRefresh("seed_migrants", { count: 16 })}
          >
            ⛵ {t("civ.act.seed_migrants")}
          </button>
          <button
            type="button"
            data-testid="civ-btn-exchange"
            disabled={!live}
            onClick={() =>
              fireAndRefresh("forbid_exchange", { enabled: !(data?.exchange_enabled ?? true) })
            }
          >
            ⚖️ {t("civ.act.toggle_exchange")} ({data?.exchange_enabled === false ? "OFF" : "ON"})
          </button>
          <button
            type="button"
            data-testid="civ-btn-erase-culture"
            disabled={!live}
            onClick={() => fireAndRefresh("erase_culture", {})}
          >
            🧹 {t("civ.act.erase_culture")}
          </button>
          <button
            type="button"
            data-testid="civ-btn-destroy-ruins"
            disabled={!live}
            onClick={() => fireAndRefresh("destroy_ruins", {})}
          >
            💥 {t("civ.act.destroy_ruins")}
          </button>
          <button
            type="button"
            data-testid="civ-btn-erase-ruin-inscriptions"
            disabled={!live}
            onClick={() => fireAndRefresh("erase_ruin_inscriptions", {})}
          >
            🪨 {tr("civ.act.erase_ruin_inscriptions", "遺跡の記録のみ消去")}
          </button>
          {isConnectome && brain && (
            <button
              type="button"
              data-testid="civ-btn-shuffle-wiring"
              disabled={!live}
              onClick={() => fireAndRefresh("shuffle_wiring", { shuffled: !brain.shuffled })}
            >
              🧠 {brain.shuffled ? t("civ.act.restore_wiring") : t("civ.act.shuffle_wiring")}
            </button>
          )}
          {hasSocial && social && (
            <>
              <button
                type="button"
                data-testid="civ-btn-abolish-norms"
                disabled={!live}
                onClick={() => fireAndRefresh("abolish_norms", { enabled: !social.norms_enabled })}
              >
                📜 {social.norms_enabled ? t("civ.act.abolish_norms") : t("civ.act.restore_norms")}
              </button>
              <button
                type="button"
                data-testid="civ-btn-shuffle-symbols"
                disabled={!live}
                onClick={() => fireAndRefresh("shuffle_symbols", {})}
              >
                🎨 {t("civ.act.shuffle_symbols")}
              </button>
            </>
          )}
        </div>
      </div>

      {(data?.ruins?.length ?? 0) > 0 && (
        <details style={{ marginBottom: "0.85rem" }} data-testid="civ-ruins-list">
          <summary className="small" style={{ cursor: "pointer", fontWeight: 600 }}>
            🏚️ {tr("civ.ruins.title", "古代遺跡と封印された技")} ({data!.ruins.length})
          </summary>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
              gap: "0.4rem",
              marginTop: "0.4rem",
            }}
          >
            {data!.ruins.slice(0, 12).map((ru) => {
              const kindKey = `civ.struct.${ru.original_kind}`;
              const kindLabel = t(kindKey) !== kindKey ? t(kindKey) : ru.original_kind;
              const skillsCount = ru.inscribed_skills?.length ?? 0;
              return (
                <div
                  key={ru.ruin_id}
                  data-testid={`civ-ruin-card-${ru.ruin_id}`}
                  role={onFocusWorld ? "button" : undefined}
                  tabIndex={onFocusWorld ? 0 : undefined}
                  title={onFocusWorld ? tr("civ.camera.glide_hint", "クリックで3Dカメラを移動") : undefined}
                  onClick={() => onFocusWorld?.(ru.x, ru.y)}
                  onKeyDown={(e) => {
                    if (onFocusWorld && (e.key === "Enter" || e.key === " ")) {
                      e.preventDefault();
                      onFocusWorld(ru.x, ru.y);
                    }
                  }}
                  style={{
                    padding: "0.4rem 0.55rem",
                    borderRadius: "6px",
                    background: "rgba(139, 92, 246, 0.08)",
                    border: "1px solid rgba(167, 139, 250, 0.35)",
                    cursor: onFocusWorld ? "pointer" : "default",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.35rem" }}>
                    <strong className="small">
                      {onFocusWorld ? "📍 " : ""}
                      {kindLabel} #{ru.ruin_id}
                    </strong>
                    <span className="badge">{tr("civ.ruins.era_badge", "第{era}時代").replace("{era}", String(ru.era_built))}</span>
                  </div>
                  <div className="small mono muted" style={{ marginTop: "0.2rem" }}>
                    {tr("civ.ruins.skills_count", "封印された技 {n} 件").replace("{n}", String(skillsCount))} ·{" "}
                    {tr("civ.ruins.excavated_count", "発掘 {n} 回").replace("{n}", String(ru.excavations))} ·{" "}
                    <span style={{ color: ru.excavations > 0 ? "#34d399" : "#c4b5fd" }}>
                      {ru.excavations > 0
                        ? tr("civ.ruins.status_rediscovered", "発掘あり")
                        : tr("civ.ruins.status_sealed", "未発掘")}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </details>
      )}

      <div>
        <h4 style={{ margin: "0 0 0.4rem 0" }}>{t("civ.chronicle.title")}</h4>
        {chronicle.length === 0 ? (
          <p className="muted small">{t("civ.chronicle.empty")}</p>
        ) : (
          <ul
            className="list small"
            data-testid="civ-chronicle-list"
            style={{ maxHeight: "220px", overflowY: "auto", paddingRight: "0.3rem" }}
          >
            {chronicle.map((ev) => {
              const emblemHex =
                typeof ev.detail?.emblem_hex === "string" && /^#[0-9a-fA-F]{3,8}$/.test(ev.detail.emblem_hex)
                  ? ev.detail.emblem_hex
                  : null;
              const evX =
                typeof ev.detail?.x === "number"
                  ? ev.detail.x
                  : typeof ev.detail?.cx === "number"
                    ? ev.detail.cx
                    : null;
              const evY =
                typeof ev.detail?.y === "number"
                  ? ev.detail.y
                  : typeof ev.detail?.cy === "number"
                    ? ev.detail.cy
                    : null;
              const hasCoord = onFocusWorld !== undefined && evX !== null && evY !== null;
              return (
                <li
                  key={ev.event_id}
                  role={hasCoord ? "button" : undefined}
                  tabIndex={hasCoord ? 0 : undefined}
                  title={hasCoord ? tr("civ.camera.glide_hint", "クリックで3Dカメラを移動") : undefined}
                  onClick={hasCoord ? () => onFocusWorld!(evX!, evY!) : undefined}
                  onKeyDown={
                    hasCoord
                      ? (e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            onFocusWorld!(evX!, evY!);
                          }
                        }
                      : undefined
                  }
                  style={{
                    display: "flex",
                    gap: "0.5rem",
                    alignItems: "baseline",
                    padding: "0.2rem 0.25rem",
                    borderRadius: "4px",
                    cursor: hasCoord ? "pointer" : "default",
                  }}
                >
                  <span>{EVENT_ICONS[ev.kind] ?? "•"}</span>
                  <span className="mono muted" style={{ whiteSpace: "nowrap" }}>
                    E{ev.era} · t={ev.tick}
                  </span>
                  {emblemHex && (
                    <span
                      style={{
                        display: "inline-block",
                        width: "10px",
                        height: "10px",
                        borderRadius: "2px",
                        background: emblemHex,
                        border: "1px solid rgba(255, 255, 255, 0.35)",
                        alignSelf: "center",
                        flexShrink: 0,
                      }}
                    />
                  )}
                  <span>
                    {formatChronicleEvent(ev, t)}
                    {hasCoord && (
                      <span className="muted" style={{ marginLeft: "0.35rem" }}>
                        📍
                      </span>
                    )}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </section>
  );
}
