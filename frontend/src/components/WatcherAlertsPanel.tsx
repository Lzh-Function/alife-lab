// Passive Long-Horizon Anomaly & Phase-Transition Watcher monitor for LiveLab.
// Shows auto-detected phase transitions, protected milestone bookmark badges,
// acknowledge controls, and one-click launch into bounded causal verification campaigns.
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError, type WatcherAlert } from "../lib/api";
import { useT } from "../i18n";

const KIND_ICONS: Record<string, string> = {
  population_collapse: "📉",
  era_transition: "🌅",
  ruin_rediscovery: "🧭",
  tech_leap: "⚡",
  polity_shift: "🛡️",
  metric_anomaly: "⚠️",
  entropy_jump: "🧬",
  division_of_labor: "🤝",
  signal_emergence: "📡",
};

function severityStyle(severity: string): { background: string; color: string } {
  if (severity === "error") return { background: "#ef4444", color: "#fff" };
  if (severity === "warn") return { background: "#f59e0b", color: "#111827" };
  return { background: "#0ea5e9", color: "#fff" };
}

function fmtVal(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(3);
}

function localizedMetric(metric: string, t: (k: string) => string): string {
  const key = `metric.${metric}`;
  const tr = t(key);
  return tr !== key ? tr : metric;
}

function localizedKind(kind: string, t: (k: string) => string): string {
  const key = `watcher.kind.${kind}`;
  const tr = t(key);
  return tr !== key ? tr : kind;
}

function localizedSeverity(severity: string, t: (k: string) => string): string {
  const key = `watcher.severity.${severity}`;
  const tr = t(key);
  return tr !== key ? tr : severity;
}

export function WatcherAlertsPanel({
  runId,
  tick,
  live,
  onSeekBookmark,
  onPairedForkCheckpoint,
}: {
  runId: string;
  tick: number;
  live: boolean;
  onSeekBookmark?: (tick: number) => void;
  onPairedForkCheckpoint?: (checkpointId: string) => Promise<void> | void;
}) {
  const t = useT();
  const qc = useQueryClient();
  const [busyAck, setBusyAck] = useState<string | null>(null);
  const [busyInvestigate, setBusyInvestigate] = useState<string | null>(null);
  const [busyFork, setBusyFork] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const tr = (key: string, fallback: string) => {
    const v = t(key);
    return v !== key ? v : fallback;
  };

  const alertsQ = useQuery({
    queryKey: ["run-alerts", runId],
    queryFn: () => api.runAlerts(runId),
    refetchInterval: live ? 3000 : false,
  });

  const alerts: WatcherAlert[] = alertsQ.data ?? [];
  const unackedCount = alerts.filter((a) => !a.acknowledged).length;

  const onAck = async (alertId: string) => {
    setBusyAck(alertId);
    setActionError(null);
    try {
      await api.ackAlert(runId, alertId);
      await qc.invalidateQueries({ queryKey: ["run-alerts", runId] });
    } catch (e) {
      setActionError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusyAck(null);
    }
  };

  const onInvestigate = async (alertId: string) => {
    setBusyInvestigate(alertId);
    setActionError(null);
    try {
      await api.investigateAlert(runId, alertId);
      await qc.invalidateQueries({ queryKey: ["run-alerts", runId] });
      await qc.invalidateQueries({ queryKey: ["research-agent-campaigns"] });
    } catch (e) {
      setActionError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusyInvestigate(null);
    }
  };

  const onForkFromBookmark = async (alertId: string, checkpointId: string) => {
    if (!onPairedForkCheckpoint) return;
    setBusyFork(alertId);
    setActionError(null);
    try {
      await onPairedForkCheckpoint(checkpointId);
    } catch (e) {
      setActionError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusyFork(null);
    }
  };

  return (
    <section className="panel" data-testid="watcher-alerts-panel" data-live-tick={tick}>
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
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <h3 style={{ margin: 0 }}>🔭 {t("watcher.title")}</h3>
          {unackedCount > 0 ? (
            <span className="badge badge-control" data-testid="watcher-unacked-badge">
              {t("watcher.unacked").replace("{n}", String(unackedCount))}
            </span>
          ) : (
            <span className="badge badge-quick" data-testid="watcher-clear-badge">
              ✓ {t("watcher.all_clear")}
            </span>
          )}
        </div>
        <button
          type="button"
          className="small ghost"
          data-testid="watcher-refresh-btn"
          onClick={() => void alertsQ.refetch()}
        >
          ↻ {t("watcher.refresh")}
        </button>
      </div>

      {alertsQ.isError && (
        <p className="error small">
          {alertsQ.error instanceof ApiError ? alertsQ.error.message : String(alertsQ.error)}
        </p>
      )}
      {actionError && (
        <p className="error small" role="alert">
          {actionError}
        </p>
      )}

      {alerts.length === 0 ? (
        <p className="muted small" style={{ margin: 0 }} data-testid="watcher-empty">
          {t("watcher.empty")}
        </p>
      ) : (
        <ul
          data-testid="watcher-alerts-list"
          style={{
            listStyle: "none",
            padding: 0,
            margin: 0,
            display: "grid",
            gap: "0.45rem",
            maxHeight: "260px",
            overflowY: "auto",
          }}
        >
          {alerts.map((alert) => {
            const icon = KIND_ICONS[alert.kind] ?? "🔔";
            return (
              <li
                key={alert.id}
                data-testid={`watcher-alert-${alert.id}`}
                style={{
                  padding: "0.5rem 0.65rem",
                  borderRadius: "7px",
                  background: alert.acknowledged
                    ? "rgba(15, 23, 42, 0.16)"
                    : alert.severity === "warn" || alert.severity === "error"
                      ? "rgba(245, 158, 11, 0.1)"
                      : "rgba(14, 165, 233, 0.08)",
                  border: `1px solid ${
                    alert.acknowledged
                      ? "var(--border)"
                      : alert.severity === "warn" || alert.severity === "error"
                        ? "rgba(245, 158, 11, 0.45)"
                        : "rgba(14, 165, 233, 0.35)"
                  }`,
                  opacity: alert.acknowledged ? 0.78 : 1,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    flexWrap: "wrap",
                    gap: "0.45rem",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                    <span>{icon}</span>
                    <strong className="small">{localizedKind(alert.kind, t)}</strong>
                    <span className="badge" style={severityStyle(alert.severity)}>
                      {localizedSeverity(alert.severity, t)}
                    </span>
                    <span className="mono muted small">t={alert.tick}</span>
                    {alert.checkpoint_id &&
                      (onSeekBookmark ? (
                        <button
                          type="button"
                          className="small"
                          data-testid={`watcher-bookmark-${alert.id}`}
                          title={tr("watcher.act.seek_bookmark", "この時点にタイムライン移動")}
                          onClick={() => {
                            const ckptTick =
                              typeof alert.detail?.checkpoint_tick === "number"
                                ? alert.detail.checkpoint_tick
                                : alert.tick;
                            onSeekBookmark(ckptTick);
                          }}
                          style={{ padding: "0.12rem 0.45rem", fontSize: "0.74rem" }}
                        >
                          📌 {t("watcher.bookmark_saved")}
                        </button>
                      ) : (
                        <span
                          className="badge badge-quick"
                          data-testid={`watcher-bookmark-${alert.id}`}
                          title={alert.checkpoint_id}
                        >
                          📌 {t("watcher.bookmark_saved")}
                        </span>
                      ))}
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                    {alert.checkpoint_id && onPairedForkCheckpoint && (
                      <button
                        type="button"
                        className="small ghost"
                        data-testid={`watcher-fork-${alert.id}`}
                        disabled={busyFork === alert.id}
                        onClick={() => void onForkFromBookmark(alert.id, alert.checkpoint_id!)}
                      >
                        ⑂ {tr("watcher.act.fork_bookmark", "ここからペア分岐比較")}
                      </button>
                    )}
                    {alert.campaign_id ? (
                      <a
                        href={`#/research?campaign=${encodeURIComponent(alert.campaign_id)}`}
                        data-testid={`watcher-campaign-link-${alert.id}`}
                        className="badge badge-quick"
                        style={{ textDecoration: "none" }}
                      >
                        {t("watcher.open_campaign")} →
                      </a>
                    ) : (
                      alert.suggested_template_id && (
                        <button
                          type="button"
                          className="small"
                          data-testid="watcher-investigate-btn"
                          disabled={busyInvestigate === alert.id}
                          onClick={() => void onInvestigate(alert.id)}
                        >
                          🔬{" "}
                          {busyInvestigate === alert.id
                            ? t("watcher.act.investigating")
                            : t("watcher.act.investigate")}
                        </button>
                      )
                    )}
                    {!alert.acknowledged ? (
                      <button
                        type="button"
                        className="small ghost"
                        data-testid={`watcher-ack-${alert.id}`}
                        disabled={busyAck === alert.id}
                        onClick={() => void onAck(alert.id)}
                      >
                        {t("watcher.act.ack")}
                      </button>
                    ) : (
                      <span className="small muted">✓ {t("watcher.acked_badge")}</span>
                    )}
                  </div>
                </div>

                <div className="small mono muted" style={{ marginTop: "0.25rem" }}>
                  {localizedMetric(alert.metric, t)}:{" "}
                  {alert.prev_value !== null ? `${fmtVal(alert.prev_value)} → ` : ""}
                  <strong>{fmtVal(alert.value)}</strong>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
