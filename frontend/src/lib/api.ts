// Typed client for the ALife Lab REST API (same-origin).
import type { Inspection } from "../components/InspectorPanel";

export interface Envelope<T> {
  api_version: string;
  server_version: string;
  data: T;
}

export interface ApiErrorBody {
  code: string;
  message: string;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

export interface Checkpoint {
  id: string;
  run_id: string;
  epoch: number;
  simulation_clock: number;
  clock_unit: string;
  logical_path: string;
  sha256: string;
  size_bytes: number;
  reason: string;
  created_at: number;
}

export interface RunSummary {
  id: string;
  name: string;
  label: string | null;
  experiment_id: string;
  parent_run_id: string | null;
  parent_checkpoint_id: string | null;
  children: string[];
  comparisons: string[];
  substrate: string;
  declared_mode: "reference" | "exploratory";
  effective_mode: "reference" | "exploratory";
  intervened: boolean;
  state: string;
  revision: number;
  seed: number;
  backend: string | null;
  target_id: string;
  profile_id: string;
  spec_hash: string;
  profile_hash: string;
  spec: {
    experiment: {
      dataset_id?: string;
      wiring?: string;
      world?: { width: number; height: number; boundary: string };
      dynamics?: { channels?: number; species?: unknown[]; n_ncas?: number };
      runner: { max_steps: number; checkpoint_interval: number };
      observations: { metrics: string[] };
    };
  };
  clock: { unit: string; value: number };
  epoch: number;
  ticks_per_second: number;
  created_at: number;
  finish_reason: string | null;
  last_error: string | null;
  latest_checkpoint: Checkpoint | null;
  restorable: boolean;
  live: null | {
    job_id: string;
    steps_per_second: number;
    worker_rss_mb: number | null;
    worker_peak_rss_mb: number | null;
    worker_cpu_percent: number | null;
  };
}

export interface RunListItem {
  id: string;
  state: string;
  tick: number;
  created_at: number;
  effective_mode: string;
  intervened: number;
  profile_id: string;
  name: string;
  substrate: string;
  spec_hash: string;
  parent_run_id: string | null;
}

export interface Preset {
  id: string;
  title_key: string;
  description_key: string;
  substrate: string;
  spec: { experiment: Record<string, unknown> & { name: string; mode: string; seed: number; world: { width: number; height: number; boundary: string }; runner: { max_steps: number; checkpoint_interval: number } } };
  spec_hash: string;
  expected_observation: string;
  negative_control: string | null;
}

export interface ProfileInfo {
  id: string;
  role: string;
  implemented: boolean;
  profile_hash: string;
}

export interface RunEvent {
  run_id: string;
  seq: number;
  clock_unit: string;
  clock_value: number | null;
  observed_at_utc: number;
  source: string;
  type: string;
  severity: string;
  payload: Record<string, unknown>;
}

export interface MetricRow {
  tick: number;
  epoch: number;
  values: Record<string, number | null>;
  post_intervention?: boolean;
}

export interface Intervention {
  id: string;
  command_id: string;
  kind: string;
  requested_clock: number | null;
  applied_clock: number | null;
  status: string;
  author: string;
  result: Record<string, unknown> | null;
}

export interface CommandResult {
  command_id: string;
  status: string;
  ack: null | { applied_clock: number | null; status: string; error?: string | null; result?: unknown };
  run?: RunSummary;
}

let cachedToken: string | null = null;

export interface BrushIntervention {
  kind: string;
  payload: Record<string, unknown>;
}

export interface ComparisonSummary {
  id: string;
  name: string;
  design: string;
  parent_run_id: string | null;
  parent_checkpoint_id: string | null;
  created_at: number;
  members: Array<{ arm: string; run: RunSummary }>;
}

export interface DivergencePoint {
  tick: number;
  distance_to_first: Array<number | null>;
  alive: number[];
  reasons: string[];
}

export interface ComparisonReport {
  comparison: ComparisonSummary;
  divergence: { metric: string | null; definition: string; common_ticks: number; sampled_ticks: number; shape_mismatch: boolean; points: DivergencePoint[] };
  metrics: Record<string, MetricRow[]>;
}

export interface Timeline {
  run_id: string;
  range: [number | null, number];
  replay: { mode: "exact_recompute" | "visual_only"; max_frames_per_request: number; note: string };
  checkpoints: Array<{ id: string; tick: number; reason: string; epoch: number }>;
  interventions: Array<{ id: string; kind: string; status: string; requested_clock: number | null; applied_clock: number | null }>;
  events: Array<{ seq: number; type: string; clock_value: number | null; severity: string }>;
}

export interface ReplayFrame extends Frame {
  header: Frame["header"] & {
    source: "checkpoint_tick" | "deterministic_replay";
    base_checkpoint_id: string;
    base_tick: number;
    steps_from_base: number;
    interventions_replayed: number;
  };
}

export interface ReplayReport {
  ok: boolean;
  status: "verified" | "mismatch" | "nothing_to_verify" | "partial";
  segments_checked: number;
  segments_total: number;
  segments: Array<{ from_tick: number; to_tick: number; ok: boolean; distance_metric?: string; distance?: number | null; interventions_replayed?: number; reason?: string }>;
}

export interface SweepSummary {
  id: string;
  name: string;
  design: "exploratory" | "confirmatory";
  state: string;
  spec_hash: string;
  spec: { sweep: Record<string, unknown> & { hypothesis?: string | null; endpoint: { metric: string; at: string | number } } };
  created_at: number;
  finished_at: number | null;
  progress: { total: number; by_state: Record<string, number> };
  members: Array<{ run_id: string; condition_index: number; condition_label: string; seed: number; state: string; tick: number }>;
}

export interface SweepComparison {
  condition_index: number;
  condition: string;
  reference: string;
  mean_difference: number | null;
  mean_difference_ci95: [number, number] | null;
  cliffs_delta: number | null;
  permutation: { p_value: number | null; method: string; permutations: number };
  p_value_holm: number | null;
  n_treatment: number;
  n_reference: number;
}

export interface SweepReport {
  sweep: { id: string; name: string; design: string; state: string; spec_hash: string; progress: SweepSummary["progress"] };
  hypothesis: string | null;
  endpoint: { metric: string; at: string | number };
  conditions: Array<{
    index: number;
    label: string;
    assignments: Record<string, unknown>;
    is_reference: boolean;
    summary: { n: number; mean: number | null; sd: number | null; median: number | null; min: number | null; max: number | null };
    values: number[];
  }>;
  comparisons: SweepComparison[];
  per_run: Array<{ run_id: string; condition_index: number; condition_label: string; seed: number; state: string; endpoint_value: number | null; endpoint_tick: number | null }>;
  excluded: Array<{ run_id: string; reason: string }>;
  timecourse: Array<{ condition_index: number; ticks: number[]; mean: Array<number | null>; sd: Array<number | null>; n: number[] }>;
  notes: Array<{ code: string; text: string; count?: number }>;
}

export interface SweepPlan {
  sweep_hash: string;
  substrate: string;
  runs: number;
  total_ticks: number;
  conditions: Array<{ index: number; label: string; assignments: Record<string, unknown> }>;
  warnings: string[];
}

export function sessionToken(): string {
  if (cachedToken !== null) return cachedToken;
  const meta = document.querySelector('meta[name="alife-token"]');
  return meta?.getAttribute("content") ?? "";
}

/** The token rotates on every server start; re-read it from the same-origin index page. */
export async function refreshSessionToken(): Promise<string> {
  const resp = await fetch("/", { cache: "no-store" });
  const html = await resp.text();
  const doc = new DOMParser().parseFromString(html, "text/html");
  cachedToken = doc.querySelector('meta[name="alife-token"]')?.getAttribute("content") ?? "";
  return cachedToken;
}

async function request<T>(method: string, path: string, body?: unknown, headers?: Record<string, string>, retried = false): Promise<T> {
  const init: RequestInit = {
    method,
    headers: {
      Accept: "application/json",
      ...(method !== "GET" ? { "X-ALife-Token": sessionToken() } : {}),
      ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
      ...headers,
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  };
  const resp = await fetch(`/api/v1${path}`, init);
  if (!resp.ok) {
    let err: ApiErrorBody = { code: "http_error", message: resp.statusText };
    try {
      const parsed = (await resp.json()) as { error?: ApiErrorBody };
      if (parsed.error) err = parsed.error;
    } catch {
      /* not JSON */
    }
    if (resp.status === 403 && err.code === "token_required" && !retried) {
      await refreshSessionToken();
      return request<T>(method, path, body, headers, true);
    }
    throw new ApiError(resp.status, err.code, err.message);
  }
  const parsed = (await resp.json()) as Envelope<T>;
  return parsed.data;
}

export function newCommandId(): string {
  return crypto.randomUUID();
}

export interface DiscoverySummary {
  id: string;
  title: string;
  claim_kind: string;
  substrate: string;
  status: string;
  evidence_level: string;
  source_run_id: string;
  created_at: number;
  updated_at: number;
  running: boolean;
}

export interface AssayCheck {
  id?: string;
  name?: string;
  kind?: string;
  purpose?: string;
  passed?: boolean;
  detail?: string;
  spec?: Record<string, unknown>;
  ctrl_spec?: Record<string, unknown>;
  steps?: number;
  midpoint?: number;
  followup?: number;
  rule?: Record<string, unknown>;
}

export interface CheckResult {
  id: string;
  summary_text?: string;
  viable_fraction?: number;
  mean_speed?: number;
  score?: number; // CLIP checks
  blank?: number;
  max_control?: number;
  max_control_prompt?: string;
  mean_mass?: number;
  seconds?: number;
  error?: string;
  per_seed?: Array<{ seed: number; viable: boolean; speed: number; mass: number; survived: number; spec_hash: string }>;
}

export interface DiscoveryDetail extends DiscoverySummary {
  source: { run_id: string; tick: number; candidate_index: number; generation: number; params: Record<string, number>; lineage: Array<{ index: number; generation: number; score: number }>; objective: string; algorithm: string; search_spec_hash: string };
  candidate_spec: Record<string, unknown>;
  candidate_spec_hash: string;
  recorded: Record<string, number>;
  assays: Array<{
    id: string;
    state: string;
    plan: {
      plan_hash?: string;
      claim_kind: string;
      campaign_id?: string;
      scoring_rule_version?: string;
      seeds?: number[];
      seed_free_initial_state?: boolean;
      checks?: AssayCheck[];
      status_rule?: string;
      max_evidence_level?: string;
      hypothesis?: Record<string, unknown>;
      budget?: Record<string, unknown>;
    };
    result: { results?: Record<string, CheckResult>; judgement?: { status: string; evidence_level: string; verdicts?: Record<string, { passed: boolean | null; reason: string }> } } | null;
    artifact_path: string | null;
    created_at: number;
    finished_at: number | null;
  }>;
  events: Array<{ at: number; kind: string; author: string; payload: Record<string, unknown> }>;
}

export interface GalleryEntry {
  id: string;
  run_id: string;
  tick: number;
  substrate: string;
  title: string;
  note: string;
  width: number;
  height: number;
  created_at: number;
  image_sha256: string;
}

export interface LineageData {
  algorithm: string;
  axis_labels: string[];
  lineage_table: { generation: number[]; parent: number[]; score: number[]; viable: number[]; u: number[][] };
  descriptors?: Record<string, number[]>;
  best: import("../components/SearchInspector").SearchCandidate;
  tick: number;
}

export const api = {
  gallery: () => request<GalleryEntry[]>("GET", "/gallery"),
  addGallery: (body: { run_id: string; tick: number; title: string; note: string; png_base64: string }) => request<GalleryEntry>("POST", "/gallery", body),
  hideGallery: (id: string) => request<{ id: string; hidden: boolean }>("DELETE", `/gallery/${id}`),
  lineage: (id: string) => request<LineageData>("GET", `/experiments/${id}/lineage`),
  candidate: (id: string, index: number) =>
    request<import("../components/InspectorPanel").Inspection>("GET", `/experiments/${id}/inspect?x=0&y=0&candidate=${index}`),
  discoveries: () => request<DiscoverySummary[]>("GET", "/discoveries"),
  discovery: (id: string) => request<DiscoveryDetail>("GET", `/discoveries/${id}`),
  createDiscovery: (body: { run_id: string; candidate: number; tick?: number; claim_kind: string; title: string }) =>
    request<DiscoveryDetail>("POST", "/discoveries", body),
  reviewDiscovery: (id: string, body: { status?: string; note?: string }) => request<DiscoveryDetail>("POST", `/discoveries/${id}/review`, body),
  startAssay: (id: string) => request<DiscoveryDetail>("POST", `/discoveries/${id}/assays`),
  discoveryRecord: (id: string) => request<Record<string, unknown>>("GET", `/discoveries/${id}/record`),
  presets: () => request<Preset[]>("GET", "/presets"),
  profiles: () => request<ProfileInfo[]>("GET", "/execution-profiles"),
  substrates: () =>
    request<
      Array<{
        slug: string;
        plugin_version: string;
        display_name_key: string;
        backends: string[];
        backend_numeric_policies?: Record<string, string[]>;
        metrics: Array<{ id: string; display_name_key: string; unit: string }>;
        interventions?: Array<string | { kind?: string; id?: string; label_key?: string }>;
      }>
    >("GET", "/substrates"),
  computeTargets: () =>
    request<{ targets: Array<{ target_id: string; status: string; capabilities: { backends: string[] }; probe?: { gpu?: { status: string; devices?: Array<{ name: string; memory_total_mib: number }> } } }> }>("GET", "/compute-targets"),
  resources: () => request<Record<string, unknown>>("GET", "/system/resources"),
  capabilities: () => request<Record<string, unknown>>("GET", "/system/capabilities"),
  runs: () => request<RunListItem[]>("GET", "/experiments"),
  run: (id: string) => request<RunSummary>("GET", `/experiments/${id}`),
  validate: (body: unknown) => request<{ report: { ok: boolean; errors: string[]; warnings: string[] }; spec_hash: string; profile_hash: string }>("POST", "/experiments/validate", body),
  create: (body: unknown) =>
    request<RunSummary>("POST", "/experiments", body, { "Idempotency-Key": `create-${newCommandId()}` }),
  control: (id: string, action: "pause" | "resume" | "step" | "checkpoints", body: Record<string, unknown> = {}) =>
    request<CommandResult>("POST", `/experiments/${id}/${action}`, { command_id: newCommandId(), ...body }),
  speed: (id: string, tps: number) =>
    request<CommandResult>("POST", `/experiments/${id}/speed`, { command_id: newCommandId(), ticks_per_second: tps }),
  intervene: (id: string, kind: string, payload: Record<string, unknown>, requestedClock: number) =>
    request<CommandResult>("POST", `/experiments/${id}/interventions`, {
      command_id: newCommandId(),
      kind,
      payload,
      requested_clock: requestedClock,
    }),
  restore: (id: string) => request<RunSummary>("POST", `/experiments/${id}/restore`, { checkpoint_id: "latest", start_paused: true }),
  cancel: (id: string) => request<RunSummary>("POST", `/experiments/${id}/cancel`),
  fork: (id: string, checkpointId: string, label?: string) =>
    request<RunSummary>("POST", `/experiments/${id}/fork`, { checkpoint_id: checkpointId, label, auto_start: true, start_paused: true }, { "Idempotency-Key": `fork-${newCommandId()}` }),
  pairedFork: (id: string, checkpointId = "now", treatment?: BrushIntervention) =>
    request<ComparisonSummary>(
      "POST",
      `/experiments/${id}/paired-fork`,
      { checkpoint_id: checkpointId, treatment_intervention: treatment ?? null, start: true, start_paused: true },
      { "Idempotency-Key": `pf-${newCommandId()}` },
    ),
  comparisons: () => request<Array<Omit<ComparisonSummary, "members">>>("GET", "/comparisons"),
  comparison: (id: string) => request<ComparisonSummary>("GET", `/comparisons/${id}`),
  comparisonReport: (id: string) => request<ComparisonReport>("GET", `/comparisons/${id}/report?max_points=1000`),
  scene: (id: string) => request<{ terrain: TerrainInfo | null }>("GET", `/experiments/${id}/inspect?x=0&y=0&scene=true`),
  inspect: (id: string, x: number, y: number, radius: number, tick?: number, mode?: "trace_self" | "trace_next_epoch") =>
    request<import("../components/InspectorPanel").Inspection>(
      "GET",
      `/experiments/${id}/inspect?x=${x}&y=${y}&radius=${radius}${tick === undefined ? "" : `&tick=${tick}`}${mode ? `&mode=${mode}` : ""}`,
    ),
  inspectCulturalGraph: (id: string) =>
    request<CulturalGraphInspection>("GET", `/experiments/${id}/inspect?x=0&y=0&view=graph`),
  exportNca: (id: string) => request<{ spec: unknown; checkpoint: { id: string; tick: number } }>("POST", `/experiments/${id}/nca/export`, {}),
  exportFlyWorldReplay: (id: string, flyId?: number) =>
    request<{
      spec: unknown;
      checkpoint: { id: string; tick: number };
      descendant: { fly_id: number; generation: number; fly_distance: number; dataset_id: string };
    }>("POST", `/experiments/${id}/fly-world/replay`, flyId !== undefined ? { fly_id: flyId } : {}),
  bffAssay: (body: { program?: string; encoding?: "text" | "hex"; run_id?: string; index?: number; tick?: number; params?: Record<string, unknown> }) =>
    request<import("../components/AssayResult").AssayResultData>("POST", "/tools/bff/assay", body),
  bffTrace: (body: { program_a: string; program_b: string; encoding: "text" | "hex"; variant: string; step_limit: number }) =>
    request<import("../components/BffDebugger").BffTrace>("POST", "/tools/bff/trace", body),
  timeline: (id: string) => request<Timeline>("GET", `/experiments/${id}/timeline`),
  replayFrames: async (id: string, start: number, count = 1, stride = 1): Promise<ReplayFrame[]> => {
    const resp = await fetch(`/api/v1/experiments/${id}/replay/frames?start=${start}&count=${count}&stride=${stride}`);
    if (!resp.ok) {
      let message = resp.statusText;
      try {
        message = ((await resp.json()) as { error: ApiErrorBody }).error.message;
      } catch {
        /* binary or empty */
      }
      throw new ApiError(resp.status, "replay_error", message);
    }
    return unpackFrames(await resp.arrayBuffer()) as ReplayFrame[];
  },
  verifyReplay: (id: string) => request<ReplayReport>("POST", `/experiments/${id}/replay/verify`),
  forkAtTick: (id: string, tick: number) =>
    request<RunSummary>("POST", `/experiments/${id}/fork`, { tick, auto_start: true, start_paused: true }, { "Idempotency-Key": `fork-${newCommandId()}` }),
  sweeps: () => request<Array<Pick<SweepSummary, "id" | "name" | "design" | "state" | "created_at" | "finished_at">>>("GET", "/sweeps"),
  sweep: (id: string) => request<SweepSummary>("GET", `/sweeps/${id}`),
  sweepReport: (id: string) => request<SweepReport>("GET", `/sweeps/${id}/report`),
  validateSweep: (spec: unknown) => request<SweepPlan>("POST", "/sweeps/validate", spec),
  createSweep: (spec: unknown) => request<SweepSummary>("POST", "/sweeps", spec, { "Idempotency-Key": `sweep-${newCommandId()}` }),
  cancelSweep: (id: string) => request<SweepSummary>("POST", `/sweeps/${id}/cancel`),
  checkpoints: (id: string) => request<Checkpoint[]>("GET", `/experiments/${id}/checkpoints`),
  events: (id: string, sinceSeq = 0) => request<RunEvent[]>("GET", `/experiments/${id}/events?since_seq=${sinceSeq}`),
  metrics: (id: string) => request<{ rows: MetricRow[]; total_points: number; stride: number }>("GET", `/experiments/${id}/metrics?max_points=2000`),
  interventions: (id: string) => request<Intervention[]>("GET", `/experiments/${id}/interventions`),
  checkpointFrame: async (id: string, checkpointId: string): Promise<Frame> => {
    const resp = await fetch(`/api/v1/experiments/${id}/checkpoints/${checkpointId}/frame`);
    if (!resp.ok) throw new ApiError(resp.status, "frame_error", resp.statusText);
    return unpackFrame(await resp.arrayBuffer());
  },
  inspectConnectome: (id: string, opts: { cellIndex?: number; port?: string; tick?: number }) => {
    const params = new URLSearchParams({ x: "0", y: "0" });
    if (opts.cellIndex !== undefined) params.set("cell_index", String(opts.cellIndex));
    if (opts.port !== undefined) params.set("port", opts.port);
    if (opts.tick !== undefined) params.set("tick", String(opts.tick));
    return request<import("../components/InspectorPanel").Inspection>("GET", `/experiments/${id}/inspect?${params.toString()}`);
  },
  inspectCivilization: (id: string, tick?: number) => {
    const params = new URLSearchParams({ x: "0", y: "0" });
    if (tick !== undefined) params.set("tick", String(tick));
    return request<CivilizationInspection>("GET", `/experiments/${id}/inspect?${params.toString()}`);
  },
  connectomeMeta: (datasetId: string) => request<ConnectomeMeta>("GET", `/connectome/${encodeURIComponent(datasetId)}/meta`),
  connectomeCells: (
    datasetId: string,
    opts: { q?: string; region?: string; role?: string; port?: string; limit?: number; offset?: number },
  ) => {
    const params = new URLSearchParams();
    if (opts.q) params.set("q", opts.q);
    if (opts.region) params.set("region", opts.region);
    if (opts.role) params.set("role", opts.role);
    if (opts.port) params.set("port", opts.port);
    if (opts.limit !== undefined) params.set("limit", String(opts.limit));
    if (opts.offset !== undefined) params.set("offset", String(opts.offset));
    return request<ConnectomeCellSearch>("GET", `/connectome/${encodeURIComponent(datasetId)}/cells?${params.toString()}`);
  },
  connectomeGeometry: async (datasetId: string): Promise<ConnectomeGeometry> => {
    const resp = await fetch(`/api/v1/connectome/${encodeURIComponent(datasetId)}/geometry`);
    if (!resp.ok) throw new ApiError(resp.status, "geometry_error", resp.statusText);
    const frame = unpackFrame(await resp.arrayBuffer());
    const h = frame.header as unknown as ConnectomeGeometryHeader;
    const n = h.num_cells;
    const raw = frame.bits;
    const posBytes = n * 6;
    const i16 = new Int16Array(raw.slice(0, posBytes).buffer);
    const positions = new Float32Array(n * 3);
    const inv = 1 / (h.pos_scale || 32000);
    for (let i = 0; i < n * 3; i++) positions[i] = i16[i] * inv;
    const roles = raw.slice(posBytes, posBytes + n);
    const regionIdx = raw.slice(posBytes + n, posBytes + 2 * n);
    return { header: h, positions, roles, regionIdx };
  },
  connectomeDatasets: () => request<ConnectomeDatasetInfo[]>("GET", "/connectome/datasets"),
  verifyConnectomeDataset: (datasetId: string) =>
    request<Record<string, unknown>>("POST", `/connectome/datasets/${encodeURIComponent(datasetId)}/verify`, {}),
  connectomeDatasetSummary: (datasetId: string) =>
    request<ConnectomeDatasetSummary>("GET", `/connectome/datasets/${encodeURIComponent(datasetId)}/summary`),
  fetchConnectomeDataset: (datasetId: string) =>
    request<ResearchJobDetail>("POST", `/connectome/datasets/${encodeURIComponent(datasetId)}/fetch`, {}),
  researchCatalog: () => request<ResearchToolSpec[]>("GET", "/tools/research/catalog"),
  researchJobs: () => request<ResearchJobSummary[]>("GET", "/tools/research/jobs"),
  researchJob: (jobId: string) => request<ResearchJobDetail>("GET", `/tools/research/jobs/${encodeURIComponent(jobId)}`),
  createResearchJob: (toolId: string, params: Record<string, unknown>) =>
    request<ResearchJobDetail>("POST", "/tools/research/jobs", { tool_id: toolId, params }),
  cancelResearchJob: (jobId: string) =>
    request<ResearchJobDetail>("POST", `/tools/research/jobs/${encodeURIComponent(jobId)}/cancel`, {}),
  researchAgentTemplates: () =>
    request<ResearchHypothesisTemplate[]>("GET", "/research-agent/templates"),
  researchAgentCampaigns: () =>
    request<ResearchCampaignSummary[]>("GET", "/research-agent/campaigns"),
  researchAgentCampaign: (campaignId: string) =>
    request<ResearchCampaignDetail>("GET", `/research-agent/campaigns/${encodeURIComponent(campaignId)}`),
  createResearchAgentCampaign: (body: CreateResearchCampaignRequest) =>
    request<ResearchCampaignDetail>("POST", "/research-agent/campaigns", body),
  cancelResearchAgentCampaign: (campaignId: string) =>
    request<ResearchCampaignDetail>("POST", `/research-agent/campaigns/${encodeURIComponent(campaignId)}/cancel`, {}),
  runAlerts: (runId: string) =>
    request<WatcherAlert[]>("GET", `/experiments/${runId}/alerts`),
  allAlerts: () => request<WatcherAlert[]>("GET", "/alerts"),
  ackAlert: (runId: string, alertId: string) =>
    request<WatcherAlert>("POST", `/experiments/${runId}/alerts/${encodeURIComponent(alertId)}/ack`, {}),
  investigateAlert: (
    runId: string,
    alertId: string,
    body?: { seeds?: number[]; horizon_ticks?: number },
  ) =>
    request<{ alert: WatcherAlert; campaign: ResearchCampaignDetail }>(
      "POST",
      `/experiments/${runId}/alerts/${encodeURIComponent(alertId)}/investigate`,
      body ?? {},
    ),
  backups: () => request<BackupList>("GET", "/backups"),
  createBackup: () => request<Record<string, unknown>>("POST", "/backups", {}),
  verifyBackup: (backupId: string) => request<Record<string, unknown>>("POST", `/backups/${encodeURIComponent(backupId)}/verify`, {}),
  testRestoreBackup: (backupId: string) => request<Record<string, unknown>>("POST", `/backups/${encodeURIComponent(backupId)}/restore`, {}),
};

export interface ConnectomeDatasetInfo {
  dataset_id: string;
  kind: "empirical" | "synthetic";
  species: string;
  version: string;
  citation: string;
  licence_note: string;
  num_files: number;
  files_present: number;
  installed: boolean;
  manifest_present: boolean;
  local_bytes: number;
  expected_bytes: number;
}

export interface ConnectomeDatasetSummary {
  dataset_id: string;
  summary: Record<string, unknown>;
  reference_checks: Array<{ name: string; expected: unknown; actual: unknown; ok: boolean; note?: string }>;
  all_checks_ok: boolean | null;
}

export interface ResearchToolParam {
  name: string;
  kind: "str" | "int" | "float" | "bool" | "select";
  default: unknown;
  label_key: string;
  cli_flag: string | null;
  choices: string[];
  min_value: number | null;
  max_value: number | null;
  step: number | null;
  required: boolean;
  is_repeatable_csv: boolean;
}

export interface ResearchToolSpec {
  id: string;
  category: "species_chimera" | "circuits_plasticity" | "learning_fit" | "embodied_social" | "cultural";
  title_key: string;
  description_key: string;
  cli_command: string[];
  supports_json: boolean;
  params: ResearchToolParam[];
  gpu_optional: boolean;
  timeout_seconds: number;
}

export interface ResearchJobSummary {
  id: string;
  tool_id: string;
  title_key: string;
  category: string;
  params: Record<string, unknown>;
  status: "running" | "completed" | "failed" | "cancelled";
  created_at: number;
  finished_at: number | null;
  elapsed_seconds: number;
  exit_code: number | null;
  stdout_tail: string;
  stderr_tail: string;
  error: string | null;
  has_result?: boolean;
}

export interface ResearchJobDetail extends ResearchJobSummary {
  result: Record<string, unknown> | null;
}

export type ResearchDirection = "greater" | "less" | "two_sided";

export interface ResearchHypothesisTemplate {
  id: string;
  title_key: string;
  description_key: string;
  null_hypothesis_key: string;
  substrate: string;
  treatment_preset_id: string;
  control_preset_id: string;
  primary_metric: string;
  secondary_metrics: string[];
  expected_direction: ResearchDirection;
  intervention_kind: string | null;
  intervention_payload: Record<string, unknown>;
  default_seeds: number[];
  default_horizon: number;
  is_null_control: boolean;
}

export type ResearchCampaignStatus =
  | "queued"
  | "running"
  | "completed"
  | "cancelled"
  | "budget_exceeded"
  | "failed";

export type ResearchCampaignVerdict = "validated" | "rejected" | "inconclusive";

export interface ResearchCampaignSummary {
  id: string;
  template_id: string | null;
  title: string;
  substrate: string;
  status: ResearchCampaignStatus;
  verdict: ResearchCampaignVerdict | null;
  evidence_level: string | null;
  discovery_id: string | null;
  progress_done: number;
  progress_total: number;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
}

export interface ResearchTrialInfo {
  id: string;
  seed: number;
  arm: "treatment" | "control" | "intervention";
  preset_id: string;
  spec_hash: string;
  horizon_ticks: number;
  intervention_tick: number | null;
  intervention_kind: string | null;
  status: string;
  primary_value: number | null;
  conservation_residual: number | null;
  elapsed_seconds: number | null;
  metrics: Record<string, number | null>;
}

export interface ResearchComparisonStats {
  mean_difference?: number | null;
  mean_difference_ci95?: [number, number] | null;
  ci_method?: string;
  cliffs_delta?: number | null;
  permutation?: {
    p_value?: number | null;
    method?: string;
    permutations?: number;
  } | null;
  p_value?: number | null;
  n_treatment?: number;
  n_reference?: number;
  treatment_mean?: number | null;
  treatment_sd?: number | null;
  control_mean?: number | null;
  control_sd?: number | null;
  reference_mean?: number | null;
  reference_sd?: number | null;
  passed?: boolean;
  [key: string]: unknown;
}

export interface ResearchSeedPair {
  seed: number;
  treatment: number | null;
  control: number | null;
  intervention: number | null;
  delta: number | null;
  intervention_delta: number | null;
}

export interface ResearchReportLocale {
  summary?: string;
  observations: string[];
  limitations: string[];
  next_experiment: string;
}

export interface ResearchCampaignReport {
  scoring_rule_version?: string;
  paired_count?: number;
  missing_treatment_seeds?: number[];
  missing_control_seeds?: number[];
  seed_pairs?: ResearchSeedPair[];
  max_conservation_residual?: number | null;
  conservation_ok?: boolean;
  first_violation_tick?: number | null;
  report_i18n?: {
    ja?: ResearchReportLocale;
    en?: ResearchReportLocale;
  };
  observations: string[];
  hypothesis: Record<string, unknown>;
  limitations: string[];
  next_experiment: string;
  stats: {
    treatment_vs_control?: ResearchComparisonStats | null;
    treatment_vs_intervention?: ResearchComparisonStats | null;
    conservation_max_residual?: number | null;
  };
}

export interface ResearchCampaignDetail extends ResearchCampaignSummary {
  hypothesis: Record<string, unknown>;
  budget: Record<string, unknown>;
  summary: Record<string, unknown>;
  report: ResearchCampaignReport;
  trials: ResearchTrialInfo[];
}

export interface CreateResearchCampaignRequest {
  template_id?: string;
  title?: string;
  treatment_preset_id?: string;
  control_preset_id?: string;
  primary_metric?: string;
  expected_direction?: ResearchDirection;
  intervention_kind?: string | null;
  intervention_payload?: Record<string, unknown>;
  seeds?: number[];
  horizon_ticks?: number;
  max_walltime_seconds?: number;
  max_runs?: number;
  include_causal_intervention?: boolean;
  source_run_id?: string;
  source_checkpoint_id?: string;
  base_spec_override?: Record<string, unknown>;
}

export interface WatcherAlert {
  id: string;
  run_id: string;
  substrate: string;
  tick: number;
  kind:
    | "population_collapse"
    | "era_transition"
    | "ruin_rediscovery"
    | "tech_leap"
    | "polity_shift"
    | "metric_anomaly"
    | string;
  severity: "info" | "warn" | "error" | string;
  metric: string;
  prev_value: number | null;
  value: number | null;
  detail: Record<string, unknown>;
  checkpoint_id: string | null;
  suggested_template_id: string | null;
  campaign_id: string | null;
  acknowledged: boolean;
  created_at: number;
}

export interface BackupItem {
  backup_id: string;
  created_at: string | null;
  file_count: number;
  total_bytes: number;
  run_count: number;
  path: string;
}

export interface BackupList {
  backups_dir: string;
  items: BackupItem[];
}

export interface Frame {
  header: {
    tick: number;
    codec: string;
    width?: number;
    height?: number;
    count?: number;
    types?: number;
    world_width?: number;
    world_height?: number;
    dropped_previews?: number;
  };
  bits: Uint8Array;
}

export function unpackFrame(buffer: ArrayBuffer): Frame {
  const view = new DataView(buffer);
  const n = view.getUint32(0, false);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n))) as Frame["header"];
  return { header, bits: new Uint8Array(buffer, 4 + n) };
}

/** Multiple frames: uint32 count, then (uint32 length, frame) repeated. */
export function unpackFrames(buffer: ArrayBuffer): Frame[] {
  const view = new DataView(buffer);
  const n = view.getUint32(0, false);
  const frames: Frame[] = [];
  let pos = 4;
  for (let i = 0; i < n; i++) {
    const size = view.getUint32(pos, false);
    frames.push(unpackFrame(buffer.slice(pos + 4, pos + 4 + size)));
    pos += 4 + size;
  }
  return frames;
}

/** Number of set bits in a packed frame (alive cells for a binary grid). */
export function popcount(bits: Uint8Array): number {
  let n = 0;
  for (const b of bits) {
    let v = b;
    while (v) {
      v &= v - 1;
      n++;
    }
  }
  return n;
}

/** Bit at index i of a numpy.packbits (big-endian bit order) buffer. */
export function bitAt(bits: Uint8Array, i: number): number {
  return (bits[i >> 3] >> (7 - (i & 7))) & 1;
}

/** Cells within a circular brush, clipped to the world (mirrors the server rule). */
export function circleCells(cx: number, cy: number, radius: number, width: number, height: number): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  const r2 = radius * radius;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      if (dx * dx + dy * dy > r2) continue;
      const x = cx + dx;
      const y = cy + dy;
      if (x >= 0 && x < width && y >= 0 && y < height) out.push([x, y]);
    }
  }
  return out;
}

export interface TerrainInfo {
  n: number;
  half_size: number;
  extent: number;
  amplitude: number;
  heights_u16_b64: string;
}

export interface ConnectomePortMeta {
  port_id: string;
  direction: "sensory" | "motor" | "circuit";
  label: string;
  description: string;
  count: number;
  selection_rule: string;
}

export interface ConnectomeMeta {
  dataset_id: string;
  species: string;
  version: string;
  num_cells: number;
  citation: string;
  licence_note: string;
  roles: Record<string, number>;
  regions: Array<{ region: string; count: number }>;
  ports: ConnectomePortMeta[];
}

export interface ConnectomeCell {
  index: number;
  source_id: number;
  cell_type: string;
  super_class: string;
  cell_class: string;
  region: string;
  side: string;
  role: string;
  neurotransmitter: string;
}

export interface ConnectomeCellSearch {
  dataset_id: string;
  total: number;
  offset: number;
  limit: number;
  items: ConnectomeCell[];
}

export interface ConnectomeGeometryHeader {
  codec: string;
  dataset_id: string;
  num_cells: number;
  pos_scale: number;
  role_names: string[];
  region_names: string[];
  bounds_nm: { min: number[]; max: number[]; scale_nm: number };
  port_indices: Record<string, number[]>;
}

export interface ConnectomeGeometry {
  header: ConnectomeGeometryHeader;
  positions: Float32Array;
  roles: Uint8Array;
  regionIdx: Uint8Array;
}

export interface ConnectomeFramePort {
  port_id: string;
  direction: "sensory" | "motor" | "circuit";
  label: string;
  count: number;
  spikes_tick: number;
  rate_hz: number;
  stim_rate_hz: number;
  silenced_count: number;
}

export interface ConnectomeFrameRegion {
  region: string;
  count: number;
  spikes_tick: number;
  intensity: number;
}

export interface ConnectomePlasticEdge {
  pre_index: number;
  post_index: number;
  pre_type: string;
  post_type: string;
  base_weight: number;
  eff_weight: number;
  scale: number;
  delta_pct: number;
}

export interface ConnectomePlasticitySummary {
  enabled: boolean;
  total_edges: number;
  changed_edges: number;
  mean_scale: number;
  min_scale: number;
  max_scale: number;
  top_changed: ConnectomePlasticEdge[];
}

export interface ConnectomeFrameHeader {
  codec: "connectome_v1";
  dataset_id: string;
  num_cells: number;
  tick: number;
  time_ms: number;
  spikes_tick: number;
  active_neurons_tick: number;
  fired_count: number;
  stimulated_count: number;
  silenced_count: number;
  ports: ConnectomeFramePort[];
  regions: ConnectomeFrameRegion[];
  plasticity?: ConnectomePlasticitySummary;
  dropped_previews?: number;
}

export interface CulturalSocialSummary {
  trade_count: number;
  trade_volume: number;
  specialization_index: number;
  division_of_labor_index: number;
  interdependence_index: number;
  repeat_partner_rate: number;
  exchange_enabled: boolean;
}

export interface CulturalKnowledgeNode {
  skill_id: number;
  parent_skill_id: number;
  secondary_parent_id: number | null;
  depth: number;
  efficiency: number;
  target_resource: string | number;
  ops: string[];
  inventor_id: number;
  inventor_dead: boolean;
  alive_holders: number;
}

export interface CulturalKnowledgeEdge {
  source: number;
  target: number;
  kind: "refine" | "compose";
}

export interface CulturalTradeNode {
  agent_id: number;
  role: "A" | "B" | "dual" | "generalist";
  energy: number;
  inv_a: number;
  inv_b: number;
  trades: number;
}

export interface CulturalTradeEdge {
  source: number;
  target: number;
  count: number;
  volume: number;
}

export interface CulturalGraphData {
  knowledge_dag: {
    nodes: CulturalKnowledgeNode[];
    edges: CulturalKnowledgeEdge[];
  };
  trade_network: {
    nodes: CulturalTradeNode[];
    edges: CulturalTradeEdge[];
  };
}

export interface CulturalGraphInspection extends Inspection {
  exchange_enabled: boolean;
  social_summary: CulturalSocialSummary;
  cultural_graph: CulturalGraphData;
}

export interface CivilizationClimateInfo {
  epoch: "temperate" | "abundance" | "drought" | "ice_age" | "mineral_surge" | string;
  fertility_mult: number;
  metabolism_mult: number;
  mineral_mult: number;
  temp_index: number;
  override: string | null;
}

export interface CivilizationChronicleEvent {
  event_id: number;
  tick: number;
  era: number;
  kind: string;
  detail: Record<string, unknown>;
}

export interface CivilizationSummary {
  population: number;
  era: number;
  structures: number;
  granaries: number;
  workshops: number;
  libraries: number;
  ruins: number;
  ruin_excavations: number;
  ruin_rediscoveries: number;
  road_coverage: number;
  trade_count: number;
  best_depth: number;
  registry_size: number;
}

export interface CivilizationSkillInfo {
  skill_id: number;
  mode: string;
  uses: number;
  depth: number;
  efficiency: number;
  ops: string[];
}

export interface CivilizationNorms {
  sharing: number;
  civic: number;
  trust: number;
  sanction: number;
}

export interface CivilizationPolityInfo {
  polity_id: number;
  member_count: number;
  centroid_x: number;
  centroid_y: number;
  emblem_hex: string;
  mean_norms: CivilizationNorms;
}

export interface CivilizationSocialInfo {
  polities_enabled: boolean;
  norms_enabled: boolean;
  symbols_enabled: boolean;
  polity_count: number;
  largest_polity_share: number;
  cultural_polarization: number;
  altruistic_transfers: number;
  sanction_events: number;
  mean_norms: CivilizationNorms;
  polities: CivilizationPolityInfo[];
}

export interface CivilizationAgentInfo {
  id: number;
  parent: number;
  age: number;
  energy: number;
  inv_a: number;
  inv_b: number;
  brain_v?: number[];
  neuron_names?: string[];
  polity_id?: number;
  emblem_hex?: string | null;
  norms?: CivilizationNorms;
  skills: CivilizationSkillInfo[];
}

export interface CivilizationBrainInfo {
  controller_kind: "mlp" | "connectome_motif" | "connectome_shuffled" | string;
  connectome_source: "drosophila_mb" | "celegans_command" | string | null;
  shuffled: boolean;
  wiring_override: boolean | null;
  chem_edge_count: number;
  gap_edge_count: number;
  pack_digest: string | null;
  neuron_names: string[];
  neuron_roles: string[];
  per_neuron_mean: number[];
  mean_activity: number;
  synchrony: number;
  plasticity_norm: number;
}

export interface CivilizationInspection {
  substrate: "civilization_world";
  tick: number;
  era: number;
  climate: CivilizationClimateInfo;
  brain?: CivilizationBrainInfo;
  social?: CivilizationSocialInfo;
  exchange_enabled: boolean;
  ledger_residuals: Record<string, number>;
  summary: CivilizationSummary;
  structures: Array<{
    struct_id: number;
    kind: string;
    x: number;
    y: number;
    era_built: number;
    uses: number;
    inscribed_skills: number[];
  }>;
  ruins: Array<{
    ruin_id: number;
    original_kind: string;
    x: number;
    y: number;
    era_built: number;
    age_ticks: number;
    excavations: number;
    inscribed_skills: number[];
  }>;
  chronicle: CivilizationChronicleEvent[];
  civ_agent?: CivilizationAgentInfo;
}
