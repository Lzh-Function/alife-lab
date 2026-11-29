// Civilization World live monitor: Era & Climate banner, Infrastructure/Ruin KPIs,
// live causal intervention controls, and automatic World Chronicle timeline.
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  api,
  ApiError,
  type CivilizationChronicleEvent,
  type CivilizationClimateInfo,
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
    .replace("{kind}", structLabel(d.kind))
    .replace("{sealed_skills}", String(d.sealed_skills ?? 0))
    .replace("{origin_era}", String(d.origin_era ?? 1))
    .replace("{peak}", String(d.peak ?? 0))
    .replace("{remaining}", String(d.remaining ?? 0));
}

export function CivilizationPanel({
  runId,
  tick,
  live,
  onIntervene,
}: {
  runId: string;
  tick: number;
  live: boolean;
  onIntervene: (kind: string, payload: Record<string, unknown>) => void;
}) {
  const t = useT();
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
  const summary = data?.summary;
  const chronicle = data?.chronicle ?? [];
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
        </div>
      </div>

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
            {chronicle.map((ev) => (
              <li
                key={ev.event_id}
                style={{ display: "flex", gap: "0.5rem", alignItems: "baseline", padding: "0.2rem 0" }}
              >
                <span>{EVENT_ICONS[ev.kind] ?? "•"}</span>
                <span className="mono muted" style={{ whiteSpace: "nowrap" }}>
                  E{ev.era} · t={ev.tick}
                </span>
                <span>{formatChronicleEvent(ev, t)}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
