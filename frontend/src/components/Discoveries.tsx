// Discovery ledger: candidates registered from searches, their pre-declared assay plan,
// results, status history and evidence level. Verdicts come only from the plan's rules.
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError, type DiscoveryDetail } from "../lib/api";
import { CPU_PROFILE } from "../lib/compute";
import { useT } from "../i18n";

const when = (t: number) => new Date(t * 1000).toLocaleString();
// "dynamics.kernels.3.m" -> "k3.m", "dynamics.growth.m" -> "m"
const paramLabel = (path: string) => {
  const k = /^dynamics\.kernels\.(\d+)\.(\w+)$/.exec(path);
  return k ? `k${k[1]}.${k[2]}` : (path.split(".").pop() ?? path);
};

export function StatusChip({ status }: { status: string }) {
  const t = useT();
  return (
    <span className={`badge discovery-${status}`} data-testid="discovery-status" data-status={status}>
      {t(`discovery.status.${status}`)}
    </span>
  );
}

export function DiscoveryList({ onOpen }: { onOpen: (id: string) => void }) {
  const t = useT();
  const list = useQuery({ queryKey: ["discoveries"], queryFn: api.discoveries, refetchInterval: 3000 });
  return (
    <div className="discoveries">
      <h2>{t("discovery.title")}</h2>
      <p className="muted small">{t("discovery.intro")}</p>
      {!list.data?.length ? (
        <p className="muted" data-testid="discovery-empty">{t("discovery.empty")}</p>
      ) : (
        <div className="table-wrap">
          <table className="table" data-testid="discovery-list">
            <thead>
              <tr>
                <th>{t("discovery.col.title")}</th>
                <th>{t("discovery.col.claim")}</th>
                <th>{t("discovery.col.status")}</th>
                <th>{t("discovery.col.evidence")}</th>
                <th>{t("discovery.col.updated")}</th>
              </tr>
            </thead>
            <tbody>
              {list.data.map((d) => (
                <tr key={d.id}>
                  <td>
                    <button className="ghost" data-testid={`open-${d.id}`} onClick={() => onOpen(d.id)}>
                      {d.title}
                    </button>
                  </td>
                  <td>{t(`discovery.claim.${d.claim_kind}`)}</td>
                  <td>
                    <StatusChip status={d.status} /> {d.running && <span className="muted small">{t("discovery.running")}</span>}
                  </td>
                  <td className="mono">{d.evidence_level}</td>
                  <td className="small muted">{when(d.updated_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function trFallback(t: (k: string) => string, key: string, fallback: string): string {
  const v = t(key);
  return v !== key ? v : fallback;
}

function CheckRow({ d, check, index }: { d: DiscoveryDetail; check: NonNullable<DiscoveryDetail["assays"][number]["plan"]["checks"]>[number]; index: number }) {
  const t = useT();
  const latest = d.assays[d.assays.length - 1];
  const checkId = check.id ?? check.name ?? `check_${index}`;
  const isAutonomous = d.claim_kind === "autonomous_hypothesis" || (check.id === undefined && check.name !== undefined);
  if (isAutonomous) {
    const passed = check.passed;
    return (
      <tr data-testid={`check-${checkId}`}>
        <td>
          {index + 1}. <strong>{check.name ?? checkId}</strong>
        </td>
        <td className="small muted">{trFallback(t, "discovery.campaign_checks", "自動検証チェック")}</td>
        <td className="small">{check.detail ?? "—"}</td>
        <td data-testid={`verdict-${checkId}`}>
          {passed === undefined || passed === null
            ? t("discovery.verdict.na")
            : passed
              ? "✓ " + t("discovery.verdict.pass")
              : "✗ " + t("discovery.verdict.fail")}
        </td>
        <td />
      </tr>
    );
  }
  const derivedFrom = (check as { from?: string }).from;
  const clipPlan = d.claim_kind === "clip_prompt_specific";
  const culturalPlan = d.claim_kind === "cumulative_culture";
  const checkPrefix = clipPlan ? "discovery.check_clip" : culturalPlan ? "discovery.check_cultural" : "discovery.check";
  const rulePrefix = clipPlan ? "discovery.rule_clip" : culturalPlan ? "discovery.rule_cultural" : "discovery.rule";
  const res = latest?.result?.results?.[derivedFrom ?? checkId];
  const verdict = latest?.result?.judgement?.verdicts?.[checkId];
  const world = check.spec ? (check.spec.experiment as { world?: { width?: number; height?: number; size?: number } } | undefined)?.world : null;
  const size = world ? (world.size ? `${world.size}×${world.size}` : `${world.width}×${world.height}`) : "";
  const open = async () => {
    const run = await api.create({ spec: check.spec, profile_id: CPU_PROFILE, ticks_per_second: 30, auto_start: true, start_paused: true });
    window.location.hash = `/lab/${run.id}`;
  };
  return (
    <tr data-testid={`check-${checkId}`}>
      <td>
        {index + 1}. <strong>{trFallback(t, `${checkPrefix}.${checkId}`, checkId)}</strong>
        {world && (
          <div className="small muted">
            {size} · {check.steps} tick
          </div>
        )}
      </td>
      <td className="small">{trFallback(t, `${rulePrefix}.${checkId}`, check.purpose ?? "—")}</td>
      <td className="small mono">
        {res?.error
          ? res.error
          : res?.summary_text
            ? res.summary_text
            : res?.score !== undefined
              ? `${t("discovery.clip_score")} ${res.score.toFixed(4)} · ${t("discovery.blank")} ${res.blank!.toFixed(4)} · "${res.max_control_prompt}" ${res.max_control!.toFixed(4)}`
              : res && res.mean_speed !== undefined
                ? `${t("discovery.viable")} ${(res.viable_fraction! * 100).toFixed(0)}% · ${t("search.speed")} ${res.mean_speed.toFixed(4)}`
                : "—"}
      </td>
      <td data-testid={`verdict-${checkId}`}>
        {verdict ? (verdict.passed === null ? t("discovery.verdict.na") : verdict.passed ? "✓ " + t("discovery.verdict.pass") : "✗ " + t("discovery.verdict.fail")) : "—"}
        {verdict && <div className="small muted">{verdict.reason}</div>}
      </td>
      <td>
        {check.spec && (
          <button type="button" className="small" onClick={open}>
            {t("discovery.open_check")}
          </button>
        )}
      </td>
    </tr>
  );
}

export function DiscoveryDetailView({ id }: { id: string }) {
  const t = useT();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["discovery", id], queryFn: () => api.discovery(id), refetchInterval: (query) => (query.state.data?.running ? 1000 : 5000) });
  const [note, setNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const d = q.data;
  if (!d) return <p className="muted">{q.error ? String(q.error) : "…"}</p>;
  const latest = d.assays.length > 0 ? d.assays[d.assays.length - 1] : undefined;
  const plan = latest?.plan;
  const planSeeds = Array.isArray(plan?.seeds) ? plan.seeds : [];
  const planChecks = Array.isArray(plan?.checks) ? plan.checks : [];
  const isAutonomous = d.claim_kind === "autonomous_hypothesis";
  const campaignId =
    plan?.campaign_id ??
    (typeof (d.source as Record<string, unknown> | undefined)?.campaign_id === "string"
      ? String((d.source as Record<string, unknown>).campaign_id)
      : null);
  const hasCandidateSpec = Boolean(d.candidate_spec && typeof (d.candidate_spec as { experiment?: unknown }).experiment === "object");
  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      await qc.invalidateQueries({ queryKey: ["discovery", id] });
      await qc.invalidateQueries({ queryKey: ["discoveries"] });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };
  const exportRecord = async () => {
    const rec = await api.discoveryRecord(id);
    const blob = new Blob([JSON.stringify(rec, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${id}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const openCandidate = async () => {
    const run = await api.create({ spec: d.candidate_spec, profile_id: CPU_PROFILE, ticks_per_second: 30, auto_start: true, start_paused: true });
    window.location.hash = `/lab/${run.id}`;
  };
  return (
    <div className="discovery-detail" data-testid="discovery-detail">
      <p>
        <a href="#/discoveries">← {t("discovery.back")}</a>
      </p>
      <h2>
        {d.title} <StatusChip status={d.status} /> <span className="badge mono" data-testid="discovery-evidence">{d.evidence_level}</span>
      </h2>
      <div className="panel">
        <h3>{t("discovery.claim_heading")}</h3>
        <p data-testid="discovery-claim">
          {trFallback(
            t,
            `discovery.claim_text.${d.claim_kind}`,
            trFallback(t, `discovery.claim.${d.claim_kind}`, d.claim_kind),
          )}
        </p>
        <dl className="stats small">
          <dt>{t("discovery.source")}</dt>
          <dd>
            {isAutonomous && campaignId ? (
              <a href={`#/research?campaign=${encodeURIComponent(campaignId)}`} data-testid="discovery-campaign-source-link">
                {trFallback(t, "discovery.open_campaign", "自律研究キャンペーンを見る")} ({campaignId}) →
              </a>
            ) : (
              <>
                <a href={`#/lab/${d.source.run_id}`}>{d.source.run_id}</a>
                {d.source.generation !== undefined && ` · ${t("search.generation")} ${d.source.generation}`}
                {d.source.candidate_index !== undefined && ` · #${d.source.candidate_index}`}
                {d.source.algorithm && ` (${d.source.algorithm})`}
                {d.substrate === "search" && (
                  <>
                    {" "}· <a href={`#/lineage/${d.source.run_id}`}>🌳 {t("lineage.open")}</a>
                  </>
                )}
              </>
            )}
          </dd>
          {Object.keys(d.source?.params ?? {}).length <= 8 &&
            Object.entries(d.source?.params ?? {}).map(([k, v]) => (
              <div key={k} style={{ display: "contents" }}>
                <dt className="mono">{paramLabel(k)}</dt>
                <dd className="mono">{Number(v).toPrecision(4)}</dd>
              </div>
            ))}
          {d.claim_kind === "cumulative_culture" ? (
            <>
              <dt>{t("metric.improvement_depth")}</dt>
              <dd className="mono">{d.recorded?.improvement_depth?.toFixed(2) ?? "—"}</dd>
              <dt>{t("metric.skill_retention_after_death")}</dt>
              <dd className="mono">{d.recorded?.skill_retention_after_death?.toFixed(3) ?? "—"}</dd>
              <dt>{t("metric.tech_utility")}</dt>
              <dd className="mono">{d.recorded?.tech_utility?.toFixed(3) ?? "—"}</dd>
              <dt>{t("metric.active_artifacts")}</dt>
              <dd className="mono">{d.recorded?.active_artifacts?.toFixed(0) ?? "—"}</dd>
            </>
          ) : isAutonomous ? (
            Object.entries(d.recorded ?? {}).map(([k, v]) => (
              <div key={k} style={{ display: "contents" }}>
                <dt>{trFallback(t, `metric.${k}`, k)}</dt>
                <dd className="mono">{typeof v === "number" && Number.isFinite(v) ? v.toPrecision(4) : String(v ?? "—")}</dd>
              </div>
            ))
          ) : (
            <>
              <dt>{t("search.score")}</dt>
              <dd className="mono">{d.recorded?.score !== undefined ? d.recorded.score.toFixed(4) : "—"}</dd>
              <dt>{t("search.speed")}</dt>
              <dd className="mono">{d.recorded?.speed !== undefined ? d.recorded.speed.toFixed(4) : "—"}</dd>
            </>
          )}
          {d.candidate_spec_hash && (
            <>
              <dt>{t("discovery.spec_hash")}</dt>
              <dd className="mono small">{d.candidate_spec_hash.slice(0, 16)}…</dd>
            </>
          )}
        </dl>
        {Object.keys(d.source?.params ?? {}).length > 8 && (
          <details className="small">
            <summary>
              {t("discovery.params")} ({Object.keys(d.source.params).length})
            </summary>
            <div className="param-grid mono">
              {Object.entries(d.source.params).map(([k, v]) => (
                <span key={k}>
                  {paramLabel(k)} = {Number(v).toPrecision(4)}
                </span>
              ))}
            </div>
          </details>
        )}
        <div className="toolbar">
          {campaignId && (
            <a
              href={`#/research?campaign=${encodeURIComponent(campaignId)}`}
              data-testid="discovery-open-campaign"
              className="badge badge-quick"
              style={{ textDecoration: "none", padding: "0.4rem 0.7rem" }}
            >
              🔬 {trFallback(t, "discovery.open_campaign", "自律研究キャンペーンを見る")} →
            </a>
          )}
          {hasCandidateSpec && (
            <button type="button" onClick={openCandidate}>
              {t("search.open_as_run")}
            </button>
          )}
          <button type="button" onClick={exportRecord} data-testid="discovery-export">
            {t("discovery.export")}
          </button>
        </div>
      </div>

      {plan && (
        <div className="panel">
          <h3>{t("discovery.plan_heading")}</h3>
          <p className="small muted">
            {t("discovery.plan_note")}{" "}
            {plan.plan_hash && <span className="mono">plan {plan.plan_hash.slice(0, 12)}</span>}
            {plan.seed_free_initial_state
              ? ` · ${t("discovery.seed_free")}`
              : planSeeds.length > 0
                ? ` · ${planSeeds.length} seeds`
                : ""}
            {plan.max_evidence_level && ` · ${t("discovery.max_level")} ${plan.max_evidence_level}`}
          </p>
          {planChecks.length > 0 && (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>{t("discovery.col.check")}</th>
                    <th>{t("discovery.col.rule")}</th>
                    <th>{t("discovery.col.result")}</th>
                    <th>{t("discovery.col.verdict")}</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {planChecks.map((c, i) => (
                    <CheckRow key={c.id ?? c.name ?? String(i)} d={d} check={c} index={i} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="toolbar">
            {!isAutonomous && (
              <button type="button" className="primary" data-testid="btn-assay" disabled={d.running} onClick={() => act(() => api.startAssay(id))}>
                {d.running ? t("discovery.running") : latest?.state === "completed" ? t("discovery.rerun") : t("discovery.run")}
              </button>
            )}
            {d.status === "new" && (
              <button type="button" data-testid="btn-triage" onClick={() => act(() => api.reviewDiscovery(id, { status: "triaged" }))}>
                {t("discovery.triage")}
              </button>
            )}
          </div>
          <p className="small muted">
            {t(d.claim_kind === "cumulative_culture" ? "discovery.levels_note_cultural" : "discovery.levels_note")}
          </p>
        </div>
      )}

      <div className="panel">
        <h3>{t("discovery.history")}</h3>
        <ul className="small" data-testid="discovery-history">
          {d.events.map((e, i) => (
            <li key={i}>
              <span className="muted">{when(e.at)}</span> · {t(`discovery.event.${e.kind}`)}
              {e.kind === "status_changed" && (
                <>
                  {" "}
                  {t(`discovery.status.${String(e.payload.from)}`)} → {t(`discovery.status.${String(e.payload.to)}`)} ({String(e.payload.evidence_level)})
                </>
              )}
              {e.kind === "note" && <> : {String(e.payload.text)}</>} <span className="muted">({e.author})</span>
            </li>
          ))}
        </ul>
        <div className="toolbar">
          <input value={note} onChange={(e) => setNote(e.target.value)} placeholder={t("discovery.note_placeholder")} maxLength={2000} style={{ flex: 1 }} />
          <button
            type="button"
            disabled={!note.trim()}
            onClick={() =>
              act(async () => {
                await api.reviewDiscovery(id, { note });
                setNote("");
              })
            }
          >
            {t("discovery.add_note")}
          </button>
        </div>
        {error && <p className="error small">{error}</p>}
      </div>
    </div>
  );
}
