// World catalog: three panes. Left = substrates by category (+ search), middle = presets of the
// selected substrate (or search hits across all substrates), right = sticky create form.
import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, ApiError, type Preset } from "../lib/api";
import { FORM_FIELDS, getPath, setPath, type FormField, type SubstrateId } from "../lib/substrates";
import { CPU_PROFILE, GPU_BACKENDS, GPU_PROFILE, OVERRIDABLE_POLICIES, gpuBackendFor, requiredPolicy, useCompute } from "../lib/compute";
import { CATEGORIES, SUBSTRATE_GUIDE } from "../guide/content";
import { useLang, useT } from "../i18n";
import {
  CONTROL_NOTE_KEY,
  SUBGROUP_ORDER,
  classifyPreset,
  extractRelatedPresetIds,
  presetSubgroup,
  type CatalogFilter,
} from "../lib/catalogMeta";
import { TargetEditor } from "./TargetEditor";
import { Help, paramHelp } from "./Help";
import { Stars } from "./GuidePage";

interface FormState {
  preset: Preset;
  name: string;
  values: Record<string, unknown>; // dotted path -> value (substrate-specific fields)
  profile_override: string | null; // null = follow the top-level CPU/GPU switch
  tps: number;
  start_paused: boolean;
}

function fieldsFor(substrate: string): FormField[] {
  return FORM_FIELDS[(substrate as SubstrateId) in FORM_FIELDS ? (substrate as SubstrateId) : "conway"];
}

function defaultTpsFor(substrate: string): number {
  if (substrate === "civilization_world") return 30;
  if (substrate === "cultural_world") return 20;
  if (substrate === "fly_embodied" || substrate === "fly_swarm") return 1000;
  if (substrate === "worm_embodied") return 30;
  if (substrate === "fly_world") return 60;
  if (substrate === "connectome") return 200;
  if (substrate === "boids") return 30;
  return 10;
}

function fromPreset(p: Preset, t: (key: string) => string, prev?: FormState): FormState {
  const exp = p.spec.experiment as Record<string, unknown>;
  const values: Record<string, unknown> = {};
  for (const f of fieldsFor(p.substrate)) values[f.path] = getPath(exp, f.path);
  const sameSubstrate = prev?.preset.substrate === p.substrate;
  const localizedTitle = t(p.title_key);
  return {
    preset: p,
    name: localizedTitle !== p.title_key ? localizedTitle : String(exp.name),
    values,
    profile_override: prev?.profile_override ?? null,
    tps: sameSubstrate && prev ? prev.tps : defaultTpsFor(p.substrate),
    start_paused: prev?.start_paused ?? false,
  };
}

function takeInitialSubstrate(): string | null {
  try {
    const s = sessionStorage.getItem("alife.catalog.substrate");
    sessionStorage.removeItem("alife.catalog.substrate");
    return s;
  } catch {
    return null;
  }
}

export function Catalog({ onOpen }: { onOpen: (runId: string) => void }) {
  const t = useT();
  const lang = useLang((s) => s.lang);
  const presets = useQuery({ queryKey: ["presets"], queryFn: api.presets });
  const profiles = useQuery({ queryKey: ["profiles"], queryFn: api.profiles });
  const substrates = useQuery({ queryKey: ["substrates"], queryFn: api.substrates });
  const targets = useQuery({ queryKey: ["compute-targets"], queryFn: api.computeTargets });
  const computeMode = useCompute((s) => s.mode);
  const [form, setForm] = useState<FormState | null>(null);
  const [selected, setSelected] = useState<string>(() => takeInitialSubstrate() ?? "conway");
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<CatalogFilter>("main");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [validation, setValidation] = useState<{ ok: boolean; errors: string[]; warnings: string[]; spec_hash?: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const presetList = useMemo(() => presets.data ?? [], [presets.data]);
  const substrateList = useMemo(() => substrates.data ?? [], [substrates.data]);
  const targetBackends = targets.data?.targets[0]?.capabilities.backends ?? [];

  const presetById = useMemo(() => new Map(presetList.map((p) => [p.id, p])), [presetList]);
  const presetIds = useMemo(() => new Set(presetList.map((p) => p.id)), [presetList]);

  useEffect(() => {
    if (!form && presetList.length) {
      const first =
        presetList.find((p) => p.substrate === selected && classifyPreset(p.id) !== "control") ??
        presetList.find((p) => p.substrate === selected) ??
        presetList.find((p) => p.id === "conway_glider") ??
        presetList[0];
      setForm(fromPreset(first, t));
      setSelected(first.substrate);
    }
  }, [presetList, form, selected, t]);

  // Toggling CPU/GPU in the top bar drops a manual profile choice.
  useEffect(() => {
    setForm((f) => (f && f.profile_override !== null ? { ...f, profile_override: null } : f));
  }, [computeMode]);

  const manifest = form ? substrateList.find((s) => s.slug === form.preset.substrate) : undefined;
  const presetPolicy = form ? (getPath(form.preset.spec.experiment as Record<string, unknown>, "dynamics.numeric_policy") as string | undefined) : undefined;
  const anyGpuBackend = manifest ? gpuBackendFor(manifest.backends, targetBackends) : null;
  // A GPU backend is usable if it accepts the preset's numeric policy, or a policy the preset
  // may be switched to without changing its meaning beyond float rounding (JAX CPU -> CUDA).
  const gpuPolicy = requiredPolicy(manifest?.backend_numeric_policies, anyGpuBackend);
  const gpuCompatible = !gpuPolicy || gpuPolicy === presetPolicy || OVERRIDABLE_POLICIES[presetPolicy ?? ""] === gpuPolicy;
  const gpuBackend = gpuCompatible ? anyGpuBackend : null;
  const isEndless = form !== null && Number(form.values["runner.max_steps"]) === 0;
  const hasEndlessProfile = (profiles.data ?? []).some((p) => p.id === "local_endless" && p.implemented);
  const autoProfile = isEndless && hasEndlessProfile ? "local_endless" : computeMode === "gpu" && gpuBackend ? GPU_PROFILE : CPU_PROFILE;
  const profileId = form?.profile_override ?? autoProfile;
  const policy = profileId === GPU_PROFILE ? requiredPolicy(manifest?.backend_numeric_policies, gpuBackend) : null;
  const policyOverride = policy && presetPolicy !== policy ? policy : null;

  const body = useMemo(() => {
    if (!form) return null;
    let overrides: Record<string, unknown> = { name: form.name };
    for (const [path, value] of Object.entries(form.values)) if (value !== undefined) overrides = setPath(overrides, path, value);
    if (policyOverride) overrides = setPath(overrides, "dynamics.numeric_policy", policyOverride);
    return { preset_id: form.preset.id, overrides, profile_id: profileId };
  }, [form, profileId, policyOverride]);

  useEffect(() => {
    if (!body) return;
    const handle = window.setTimeout(() => {
      api
        .validate(body)
        .then((r) => setValidation({ ...r.report, spec_hash: r.spec_hash }))
        .catch((e) => setValidation({ ok: false, errors: [e instanceof ApiError ? e.message : String(e)], warnings: [] }));
    }, 250);
    return () => window.clearTimeout(handle);
  }, [body]);

  const submit = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!form || !body) return;
    setBusy(true);
    setError(null);
    try {
      const run = await api.create({ ...body, ticks_per_second: form.tps, auto_start: true, start_paused: form.start_paused });
      onOpen(run.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  const setValue = (path: string, value: unknown) =>
    setForm((f) => (f ? { ...f, values: { ...f.values, [path]: value } } : f));

  const choosePreset = (p: Preset) => {
    setForm(fromPreset(p, t, form ?? undefined));
    setSelected(p.substrate);
    if (classifyPreset(p.id) === "control" && filter === "main") setDrawerOpen(true);
  };

  const chooseSubstrate = (slug: string) => {
    setSelected(slug);
    setQuery("");
    setDrawerOpen(false);
    if (form?.preset.substrate !== slug) {
      const first =
        presetList.find((p) => p.substrate === slug && classifyPreset(p.id) !== "control") ??
        presetList.find((p) => p.substrate === slug);
      if (first) setForm(fromPreset(first, t, form ?? undefined));
    }
  };

  const titleOf = (slug: string) => {
    const m = substrateList.find((s) => s.slug === slug);
    const guideTitle = lang === "ja" ? SUBSTRATE_GUIDE[slug]?.title : undefined;
    return guideTitle ?? (m ? t(m.display_name_key) : t(`substrate.${slug}`));
  };

  const q = query.trim().toLowerCase();
  const baseHits = q
    ? presetList.filter((p) => {
        const subKey = presetSubgroup(p.substrate, p.id);
        return [
          p.id,
          t(p.title_key),
          t(p.description_key),
          p.substrate,
          titleOf(p.substrate),
          SUBSTRATE_GUIDE[p.substrate]?.title ?? "",
          subKey ? t(subKey) : "",
        ]
          .join(" ")
          .toLowerCase()
          .includes(q);
      })
    : presetList.filter((p) => p.substrate === selected);

  const mainHits = baseHits.filter((p) => classifyPreset(p.id) !== "control");
  const quickHits = baseHits.filter((p) => classifyPreset(p.id) === "quick");
  const controlHits = baseHits.filter((p) => classifyPreset(p.id) === "control");
  const visibleHits =
    filter === "main" ? mainHits : filter === "quick" ? quickHits : filter === "control" ? controlHits : baseHits;

  const grouped = CATEGORIES.map((c) => ({
    ...c,
    title: t(`cat.${c.id}`),
    items: substrateList.filter((s) => SUBSTRATE_GUIDE[s.slug]?.category === c.id),
  }));
  const others = substrateList.filter((s) => !SUBSTRATE_GUIDE[s.slug]);
  if (others.length) grouped.push({ id: "ca", title: t("catalog.other"), note: "", items: others });

  const guide = SUBSTRATE_GUIDE[selected];

  const card = (p: Preset) => {
    const role = classifyPreset(p.id);
    const mode = String((p.spec.experiment as Record<string, unknown>).mode);
    const relatedIds = extractRelatedPresetIds(p.negative_control, p.id, presetIds);
    const fallbackNoteKey = CONTROL_NOTE_KEY[p.id];
    const modeLabel = mode === "reference" ? t("catalog.mode.reference") : t("catalog.mode.exploratory");

    return (
      <div
        key={p.id}
        role="button"
        tabIndex={0}
        data-testid={`preset-${p.id}`}
        className={`card ${form?.preset.id === p.id ? "selected" : ""}`}
        onClick={() => choosePreset(p)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            choosePreset(p);
          }
        }}
      >
        <strong>
          {t(p.title_key)}
          {role === "control" && <span className="badge badge-control">{t("catalog.control_badge")}</span>}
          {role === "quick" && <span className="badge badge-quick">{t("catalog.quick_badge")}</span>}
          {mode === "reference" && <span className="badge">{modeLabel}</span>}
        </strong>
        <span>{t(p.description_key)}</span>
        {lang === "en" && p.expected_observation && (
          <small className="muted">
            {t("catalog.expected")}: {p.expected_observation}
          </small>
        )}
        {relatedIds.length > 0 ? (
          <div className="card-pair-row small muted">
            <span>{role === "control" ? t("catalog.paired_main") : t("catalog.paired_control")}:</span>
            {relatedIds.map((rid) => {
              const target = presetById.get(rid);
              if (!target) return null;
              return (
                <button
                  key={rid}
                  type="button"
                  className="link-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    choosePreset(target);
                  }}
                >
                  {t(target.title_key)} ({t("catalog.switch_control")})
                </button>
              );
            })}
          </div>
        ) : fallbackNoteKey ? (
          <small className="muted">
            {t("catalog.paired_control")}: {t(fallbackNoteKey)}
          </small>
        ) : (
          lang === "en" &&
          p.negative_control && (
            <small className="muted">
              {t("catalog.negative_control")}: {p.negative_control}
            </small>
          )
        )}
        {q && <small className="muted">{titleOf(p.substrate)}</small>}
      </div>
    );
  };

  const renderCardList = (items: Preset[]) => {
    const order = !q ? SUBGROUP_ORDER[selected] : undefined;
    if (!order || items.length === 0) {
      return <div className="cards">{items.map(card)}</div>;
    }
    const assigned = new Set<string>();
    const sections = order.map((groupKey) => {
      const groupItems = items.filter((p) => {
        const g = presetSubgroup(p.substrate, p.id);
        if (g === groupKey) {
          assigned.add(p.id);
          return true;
        }
        return false;
      });
      return { groupKey, groupItems };
    });
    const rest = items.filter((p) => !assigned.has(p.id));
    return (
      <>
        {sections
          .filter((s) => s.groupItems.length > 0)
          .map((s) => (
            <div key={s.groupKey} className="preset-subgroup">
              <h3 className="subgroup-title">{t(s.groupKey)}</h3>
              <div className="cards">{s.groupItems.map(card)}</div>
            </div>
          ))}
        {rest.length > 0 && <div className="cards">{rest.map(card)}</div>}
      </>
    );
  };

  const filterCounts: Record<CatalogFilter, number> = {
    main: mainHits.length,
    all: baseHits.length,
    quick: quickHits.length,
    control: controlHits.length,
  };

  return (
    <div className="catalog3">
      <nav className="catalog-nav" aria-label="substrates">
        <input
          type="search"
          className="catalog-search"
          data-testid="catalog-search"
          placeholder={t("catalog.search")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        {grouped.map((c) => (
          <div key={c.id} className="catalog-cat">
            <div className="catalog-cat-title" title={lang === "ja" ? c.note : ""}>
              {c.title}
            </div>
            {c.items.map((s) => {
              const g = SUBSTRATE_GUIDE[s.slug];
              const gpu = s.backends.some((b) => b === "cupy" || b === "jax_cuda");
              return (
                <button
                  key={s.slug}
                  type="button"
                  data-testid={`substrate-${s.slug}`}
                  className={`substrate-item ${selected === s.slug && !q ? "active" : ""}`}
                  onClick={() => chooseSubstrate(s.slug)}
                >
                  <span>{lang === "ja" ? (g?.title ?? t(s.display_name_key)) : t(s.display_name_key)}</span>
                  <span className="substrate-meta">
                    {g && <Stars level={g.level} />}
                    {gpu && <span className="badge badge-gpu">GPU</span>}
                  </span>
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <section className="catalog-presets">
        {q ? (
          <h2>
            {t("catalog.search_results")} <span className="muted small">({baseHits.length})</span>
          </h2>
        ) : (
          <>
            <h2>
              {titleOf(selected)}
              {guide && <Stars level={guide.level} />}
            </h2>
            {guide && lang === "ja" && (
              <div className="substrate-intro" data-testid="substrate-intro">
                <p>{guide.oneLine}</p>
                <a href={`#/guide/${selected}`}>{t("catalog.open_guide")} →</a>
              </div>
            )}
          </>
        )}
        <div className="filter-bar" role="group" aria-label="preset filter">
          {(["main", "all", "quick", "control"] as CatalogFilter[]).map((fk) => (
            <button
              key={fk}
              type="button"
              data-testid={`catalog-filter-${fk}`}
              className={`filter-pill ${filter === fk ? "active" : ""}`}
              onClick={() => setFilter(fk)}
            >
              {t(`catalog.filter.${fk}`)} ({filterCounts[fk]})
            </button>
          ))}
        </div>
        {visibleHits.length > 0 ? renderCardList(visibleHits) : <p className="muted small">{t("catalog.no_presets_in_filter")}</p>}
        {filter === "main" && controlHits.length > 0 && (
          <details
            className="control-drawer"
            data-testid="catalog-controls-drawer"
            open={drawerOpen}
            onToggle={(e) => setDrawerOpen(e.currentTarget.open)}
          >
            <summary>{t("catalog.controls_drawer").replace("{count}", String(controlHits.length))}</summary>
            {renderCardList(controlHits)}
          </details>
        )}
        {q && baseHits.length === 0 && <p className="muted">{t("catalog.no_results")}</p>}
      </section>

      {form && (
        <section className="catalog-form">
          <h2>{t("catalog.create")}</h2>
          <form className="form" onSubmit={submit} data-testid="create-form">
            <fieldset>
              <legend>
                {t("form.spec_legend")} · {titleOf(form.preset.substrate)} ·{" "}
                {String((form.preset.spec.experiment as Record<string, unknown>).mode) === "reference"
                  ? t("catalog.mode.reference")
                  : t("catalog.mode.exploratory")}
              </legend>
              <div className="muted small form-preset">{t(form.preset.title_key)}</div>
              <label>
                <span className="label-row">
                  {t("form.name")} <Help text={paramHelp(form.preset.substrate, "name")} />
                </span>
                <input data-testid="input-name" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} maxLength={120} />
              </label>
              {fieldsFor(form.preset.substrate)
                .filter((f) => {
                  if (f.path === "dynamics.controller.connectome_source") {
                    return form.values["dynamics.controller.kind"] !== undefined && form.values["dynamics.controller.kind"] !== "mlp";
                  }
                  if (form.values[f.path] === undefined) return false;
                  if (
                    f.path === "asal.prompts" &&
                    form.values["asal.frames"] !== undefined &&
                    getPath(form.preset.spec.experiment as Record<string, unknown>, "dynamics.objective") !== "lenia_clip_target"
                  ) {
                    return false;
                  }
                  return true;
                })
                .map((f) => (
                <label key={f.path}>
                  <span className="label-row">
                    {t(f.labelKey)} <Help text={paramHelp(form.preset.substrate, f.path)} testId={`help-${f.path}`} />
                  </span>
                  {f.kind === "select" ? (
                    <select
                      data-testid={`field-${f.path}`}
                      value={String(form.values[f.path] ?? f.options?.[0]?.value ?? "")}
                      onChange={(e) => setValue(f.path, e.target.value)}
                    >
                      {(f.options ?? []).map((o) => (
                        <option key={o.value} value={o.value}>
                          {t(o.labelKey)}
                        </option>
                      ))}
                    </select>
                  ) : f.kind === "textlist" ? (
                    <input
                      data-testid={`field-${f.path}`}
                      value={((form.values[f.path] as string[] | undefined) ?? []).join("; ")}
                      onChange={(e) =>
                        setValue(
                          f.path,
                          e.target.value
                            .split(";")
                            .map((v) => v.trim())
                            .filter(Boolean),
                        )
                      }
                    />
                  ) : f.kind === "bool" ? (
                    <input
                      type="checkbox"
                      data-testid={`field-${f.path}`}
                      checked={Boolean(form.values[f.path])}
                      onChange={(e) => setValue(f.path, e.target.checked)}
                    />
                  ) : (
                    <input
                      type="number"
                      data-testid={`field-${f.path}`}
                      min={f.min}
                      max={f.max}
                      step={f.kind === "int" ? 1 : "any"}
                      disabled={f.path === "runner.max_steps" && Number(form.values[f.path]) === 0}
                      value={String(form.values[f.path] ?? "")}
                      onChange={(e) => setValue(f.path, e.target.value === "" ? "" : Number(e.target.value))}
                    />
                  )}
                  {f.path === "runner.max_steps" && form.preset.substrate !== "search" && (
                    <span className="inline small muted" style={{ marginTop: "0.25rem", display: "flex", alignItems: "center", gap: "0.35rem" }}>
                      <input
                        type="checkbox"
                        data-testid="toggle-endless-mode"
                        checked={Number(form.values["runner.max_steps"]) === 0}
                        onChange={(e) => {
                          if (e.target.checked) {
                            setValue("runner.max_steps", 0);
                          } else {
                            const orig = Number(getPath(form.preset.spec.experiment as Record<string, unknown>, "runner.max_steps"));
                            setValue("runner.max_steps", orig > 0 ? orig : 5000);
                          }
                        }}
                      />
                      {t("form.endless_mode")}
                    </span>
                  )}
                </label>
              ))}
              {form.preset.substrate === "nca_train" && (
                <TargetEditor
                  size={Number(form.values["target.size"]) || 40}
                  active={form.values.target !== undefined}
                  onChange={(target) =>
                    setForm((f) => {
                      if (!f) return f;
                      const values = { ...f.values };
                      if (target) values.target = target;
                      else delete values.target;
                      return { ...f, values };
                    })
                  }
                />
              )}
            </fieldset>
            <fieldset>
              <legend>{t("form.compute_legend")}</legend>
              <div className="compute-note small" data-testid="compute-note">
                {profileId === GPU_PROFILE && gpuBackend
                  ? t("compute.note.gpu").replace("{backend}", gpuBackend)
                  : computeMode === "gpu" && !gpuBackend
                    ? anyGpuBackend && !gpuCompatible
                      ? t("compute.note.gpu_incompatible")
                      : manifest?.backends.some((b) => (GPU_BACKENDS as readonly string[]).includes(b))
                        ? t("compute.gpu_unavailable")
                        : t("compute.note.no_gpu")
                    : t("compute.note.cpu")}
                {policyOverride && <div className="notice">{t("compute.note.policy").split("{policy}").join(policyOverride)}</div>}
              </div>
              <label>
                <span className="label-row">
                  {t("form.profile")} <Help text={paramHelp(form.preset.substrate, "profile")} />
                </span>
                <select
                  data-testid="input-profile"
                  value={profileId}
                  onChange={(e) => setForm({ ...form, profile_override: e.target.value })}
                >
                  {(profiles.data ?? []).map((p) => (
                    <option key={p.id} value={p.id} disabled={!p.implemented}>
                      {p.id} ({p.role}){p.implemented ? "" : ` — ${t("form.profile.unimplemented")}`}
                    </option>
                  ))}
                </select>
                {form.profile_override !== null && (
                  <span className="small">
                    {t("compute.manual")}{" "}
                    <button type="button" className="linklike" onClick={() => setForm({ ...form, profile_override: null })}>
                      {t("compute.follow")}
                    </button>
                  </span>
                )}
              </label>
              <label>
                <span className="label-row">
                  {t("form.tps")} <Help text={paramHelp(form.preset.substrate, "tps")} />
                </span>
                <input data-testid="input-tps" type="number" min={0} max={10000} step="any" value={form.tps} onChange={(e) => setForm({ ...form, tps: Number(e.target.value) })} />
              </label>
              <label className="inline">
                <input data-testid="input-start-paused" type="checkbox" checked={form.start_paused} onChange={(e) => setForm({ ...form, start_paused: e.target.checked })} />
                {t("form.start_paused")} <Help text={paramHelp(form.preset.substrate, "start_paused")} />
              </label>
            </fieldset>
            <p className="muted small">{t("form.science_note")}</p>
            {validation && (
              <div className={validation.ok ? "notice small" : "error small"} data-testid="validation">
                <strong>{t("form.validation")}:</strong> {validation.ok ? "OK" : validation.errors.join("; ")}
                {validation.warnings.map((w) => (
                  <div key={w}>⚠ {w}</div>
                ))}
                {validation.spec_hash && <div className="mono">spec {validation.spec_hash.slice(0, 16)}…</div>}
              </div>
            )}
            {error && <p className="error" role="alert">{error}</p>}
            <button type="submit" className="primary" data-testid="btn-create" disabled={busy || validation?.ok === false}>
              {t("form.submit")}
            </button>
          </form>
        </section>
      )}
    </div>
  );
}
