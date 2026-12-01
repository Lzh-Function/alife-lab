"""Browser-operated Autonomous Research Agent Loop (ADR 0060).

Executes declarative, budget-bounded paired-control + midpoint causal-intervention
campaigns strictly over validated allow-listed presets, metrics, and tick-boundary
interventions (zero arbitrary code execution or shell calls). All outcomes —
validated, inconclusive, and rejected — are persisted to SQLite and registered in
the ``DiscoveryLedger`` to prevent cherry-picking.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from alife_lab.analysis import stats
from alife_lab.core.hashing import canonical_json
from alife_lab.core.spec import ExperimentSpec
from alife_lab.substrates import get_adapter, get_manifest

if TYPE_CHECKING:
    from alife_lab.service.controller import Controller

VALID_DIRECTIONS = ("greater", "less", "two_sided")
MIN_SEEDS = 2
MAX_SEEDS = 12
MIN_HORIZON = 20
MAX_HORIZON = 2000
MAX_WALLTIME_SECONDS = 1800.0
MIN_RUNS_BUDGET = 2
MAX_RUNS_BUDGET = 36


@dataclass(frozen=True)
class ResearchTemplate:
    id: str
    title_key: str
    description_key: str
    null_hypothesis_key: str
    substrate: str
    treatment_preset_id: str
    control_preset_id: str
    primary_metric: str
    secondary_metrics: tuple[str, ...]
    expected_direction: str
    intervention_kind: str | None
    intervention_payload: dict[str, Any]
    default_seeds: tuple[int, ...]
    default_horizon: int
    is_null_control: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title_key": self.title_key,
            "description_key": self.description_key,
            "null_hypothesis_key": self.null_hypothesis_key,
            "substrate": self.substrate,
            "treatment_preset_id": self.treatment_preset_id,
            "control_preset_id": self.control_preset_id,
            "primary_metric": self.primary_metric,
            "secondary_metrics": list(self.secondary_metrics),
            "expected_direction": self.expected_direction,
            "intervention_kind": self.intervention_kind,
            "intervention_payload": dict(self.intervention_payload),
            "default_seeds": list(self.default_seeds),
            "default_horizon": int(self.default_horizon),
            "is_null_control": bool(self.is_null_control),
        }


RESEARCH_TEMPLATES: tuple[ResearchTemplate, ...] = (
    ResearchTemplate(
        id="civ_norms_altruism",
        title_key="agent.tpl.civ_norms_altruism.title",
        description_key="agent.tpl.civ_norms_altruism.description",
        null_hypothesis_key="agent.tpl.civ_norms_altruism.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_polities",
        control_preset_id="civilization_world_no_norms",
        primary_metric="altruistic_transfers",
        secondary_metrics=("sanction_events", "mean_energy"),
        expected_direction="greater",
        intervention_kind="abolish_norms",
        intervention_payload={"enabled": False},
        default_seeds=(101, 102, 103),
        default_horizon=140,
        is_null_control=False,
    ),
    ResearchTemplate(
        id="civ_symbols_polarization",
        title_key="agent.tpl.civ_symbols_polarization.title",
        description_key="agent.tpl.civ_symbols_polarization.description",
        null_hypothesis_key="agent.tpl.civ_symbols_polarization.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_polities",
        control_preset_id="civilization_world_random_symbols",
        primary_metric="cultural_polarization",
        secondary_metrics=("polity_count", "largest_polity_share"),
        expected_direction="greater",
        intervention_kind="shuffle_symbols",
        intervention_payload={},
        default_seeds=(101, 102, 103),
        default_horizon=140,
        is_null_control=False,
    ),
    ResearchTemplate(
        id="civ_connectome_synchrony",
        title_key="agent.tpl.civ_connectome_synchrony.title",
        description_key="agent.tpl.civ_connectome_synchrony.description",
        null_hypothesis_key="agent.tpl.civ_connectome_synchrony.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_connectome_worm",
        control_preset_id="civilization_world_connectome_shuffled",
        primary_metric="brain_synchrony",
        secondary_metrics=("brain_mean_activity", "trade_count"),
        expected_direction="greater",
        intervention_kind="shuffle_wiring",
        intervention_payload={"shuffled": True},
        default_seeds=(101, 102, 103),
        default_horizon=120,
        is_null_control=False,
    ),
    ResearchTemplate(
        id="civ_roads_corridors",
        title_key="agent.tpl.civ_roads_corridors.title",
        description_key="agent.tpl.civ_roads_corridors.description",
        null_hypothesis_key="agent.tpl.civ_roads_corridors.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_endless",
        control_preset_id="civilization_world_no_roads",
        primary_metric="road_coverage",
        secondary_metrics=("mean_road_intensity", "trade_count"),
        expected_direction="greater",
        intervention_kind=None,
        intervention_payload={},
        default_seeds=(101, 102, 103),
        default_horizon=140,
        is_null_control=False,
    ),
    ResearchTemplate(
        id="civ_null_sanity_check",
        title_key="agent.tpl.civ_null_sanity_check.title",
        description_key="agent.tpl.civ_null_sanity_check.description",
        null_hypothesis_key="agent.tpl.civ_null_sanity_check.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_no_norms",
        control_preset_id="civilization_world_no_norms",
        primary_metric="altruistic_transfers",
        secondary_metrics=("sanction_events",),
        expected_direction="greater",
        intervention_kind=None,
        intervention_payload={},
        default_seeds=(101, 102, 103),
        default_horizon=80,
        is_null_control=True,
    ),
)

TEMPLATE_MAP: dict[str, ResearchTemplate] = {t.id: t for t in RESEARCH_TEMPLATES}


def list_templates() -> list[dict[str, Any]]:
    """Return all built-in declarative research hypothesis templates."""
    return [t.to_dict() for t in RESEARCH_TEMPLATES]


def _build_trial_spec(
    base_spec: ExperimentSpec,
    *,
    seed: int,
    horizon_ticks: int,
    required_metrics: list[str],
    declared_metrics: set[str],
) -> ExperimentSpec:
    raw = json.loads(json.dumps(base_spec.model_dump(mode="json")))
    exp = raw["experiment"]
    exp["seed"] = int(seed)
    runner = exp.setdefault("runner", {})
    runner["max_steps"] = int(horizon_ticks)
    if "observations" in exp and isinstance(exp["observations"], dict):
        cur = list(exp["observations"].get("metrics") or [])
        for m in required_metrics:
            if m in declared_metrics and m not in cur:
                cur.append(m)
        exp["observations"]["metrics"] = cur
    return ExperimentSpec.model_validate(raw)


def _run_single_trial(
    *,
    substrate: str,
    spec: ExperimentSpec,
    arm: str,
    horizon_ticks: int,
    primary_metric: str,
    intervention_kind: str | None,
    intervention_payload: dict[str, Any],
    cancel_event: threading.Event,
    deadline_monotonic: float,
) -> dict[str, Any]:
    """Run one deterministic trial synchronously inside a worker thread (no DB writes)."""
    t0 = time.perf_counter()
    ad = get_adapter(substrate)
    state = ad.initialize(spec)
    applied_tick: int | None = None
    mid = max(1, horizon_ticks // 2)

    for step_idx in range(1, horizon_ticks + 1):
        if step_idx % 8 == 0 or step_idx == 1:
            if cancel_event.is_set():
                return {"status": "cancelled", "elapsed_seconds": time.perf_counter() - t0}
            if time.monotonic() >= deadline_monotonic:
                return {"status": "budget_exceeded", "elapsed_seconds": time.perf_counter() - t0}
        state = ad.step(state, spec)
        if arm == "intervention" and intervention_kind and step_idx == mid:
            state, _receipt = ad.apply_intervention(
                state, spec, intervention_kind, dict(intervention_payload)
            )
            applied_tick = step_idx

    raw_metrics = ad.metrics(state, spec)
    clean_metrics: dict[str, float | None] = {
        str(k): (float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None)
        for k, v in raw_metrics.items()
    }
    primary_val = clean_metrics.get(primary_metric)
    residual = clean_metrics.get("resource_ledger_residual")
    return {
        "status": "completed",
        "metrics": clean_metrics,
        "primary_value": primary_val,
        "conservation_residual": residual,
        "intervention_tick": applied_tick,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def _enrich_comparison(x: list[float], y: list[float], seed: int) -> dict[str, Any]:
    comp = stats.compare(x, y, seed=seed)
    dx = stats.describe(x)
    dy = stats.describe(y)
    comp["treatment"] = dx
    comp["reference"] = dy
    comp["treatment_mean"] = dx["mean"]
    comp["treatment_sd"] = dx["sd"]
    comp["reference_mean"] = dy["mean"]
    comp["reference_sd"] = dy["sd"]
    comp["p_value"] = (comp.get("permutation") or {}).get("p_value")
    return comp


def _direction_matches(
    diff: float, delta: float, expected_direction: str, min_effect: float
) -> bool:
    if expected_direction == "greater":
        return diff > 0.0 and delta >= min_effect
    if expected_direction == "less":
        return diff < 0.0 and delta <= -min_effect
    return abs(delta) >= min_effect


def _check_primary_comparison(
    comp: dict[str, Any], expected_direction: str, n: int, min_effect: float = 0.33
) -> bool:
    diff = comp.get("mean_difference")
    delta = comp.get("cliffs_delta")
    p_val = (comp.get("permutation") or {}).get("p_value")
    if diff is None or delta is None or p_val is None:
        return False
    if abs(float(diff)) <= 1e-9:
        return False
    if n <= 3:
        eff_ok = _direction_matches(float(diff), float(delta), expected_direction, 0.67)
        p_thresh = max(0.10, 2.0 / math.comb(2 * n, n) + 1e-9)
        return eff_ok and float(p_val) <= p_thresh
    eff_ok = _direction_matches(float(diff), float(delta), expected_direction, min_effect)
    return eff_ok and float(p_val) <= 0.10


def _check_causal_comparison(
    comp: dict[str, Any], expected_direction: str, min_effect: float = 0.33
) -> bool:
    diff = comp.get("mean_difference")
    delta = comp.get("cliffs_delta")
    if diff is None or delta is None:
        return False
    if abs(float(diff)) <= 1e-9:
        return False
    return _direction_matches(float(diff), float(delta), expected_direction, min_effect)


def evaluate_campaign(
    *,
    hypothesis: dict[str, Any],
    budget: dict[str, Any],
    trials: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    """Evaluate trial results and produce ``(verdict, evidence_level, summary, report)``."""
    expected_dir = str(hypothesis["expected_direction"])
    metric = str(hypothesis["primary_metric"])
    t_vals = [
        float(tr["primary_value"])
        for tr in trials
        if tr["arm"] == "treatment"
        and tr["status"] == "completed"
        and tr["primary_value"] is not None
    ]
    c_vals = [
        float(tr["primary_value"])
        for tr in trials
        if tr["arm"] == "control"
        and tr["status"] == "completed"
        and tr["primary_value"] is not None
    ]
    i_vals = [
        float(tr["primary_value"])
        for tr in trials
        if tr["arm"] == "intervention"
        and tr["status"] == "completed"
        and tr["primary_value"] is not None
    ]
    residuals = [
        float(tr["conservation_residual"])
        for tr in trials
        if tr["status"] == "completed" and tr["conservation_residual"] is not None
    ]
    max_residual = max(residuals) if residuals else None

    t_vs_c = _enrich_comparison(t_vals, c_vals, seed=0)
    t_vs_i = _enrich_comparison(t_vals, i_vals, seed=1) if i_vals else None

    n_pair = min(len(t_vals), len(c_vals))
    primary_ok = n_pair >= MIN_SEEDS and _check_primary_comparison(t_vs_c, expected_dir, n_pair)
    t_vs_c["passed"] = primary_ok
    causal_ok = (
        t_vs_i is not None
        and min(len(t_vals), len(i_vals)) >= MIN_SEEDS
        and _check_causal_comparison(t_vs_i, expected_dir)
    )
    if t_vs_i is not None:
        t_vs_i["passed"] = causal_ok

    if not primary_ok:
        verdict = "rejected"
        evidence_level = "E1"
    elif t_vs_i is None:
        verdict = "validated"
        evidence_level = "E2"
    elif causal_ok:
        verdict = "validated"
        evidence_level = "E3"
    else:
        verdict = "inconclusive"
        evidence_level = "E2"

    t_mean = t_vs_c["treatment_mean"]
    c_mean = t_vs_c["reference_mean"]
    delta = t_vs_c["cliffs_delta"]
    p_val = (t_vs_c["permutation"] or {}).get("p_value")
    observations: list[str] = [
        (
            f"Paired {n_pair}-seed comparison on '{metric}' at tick "
            f"{budget['horizon_ticks']}: treatment mean={_fmt(t_mean)}, "
            f"control mean={_fmt(c_mean)}, mean_diff={_fmt(t_vs_c['mean_difference'])}, "
            f"Cliff's delta={_fmt(delta)}, permutation p={_fmt(p_val)}."
        )
    ]
    if t_vs_i is not None:
        observations.append(
            f"Midpoint causal intervention ('{hypothesis.get('intervention_kind')}' at tick "
            f"{int(budget['horizon_ticks']) // 2}): intervention mean="
            f"{_fmt(t_vs_i['reference_mean'])}, treatment-minus-intervention="
            f"{_fmt(t_vs_i['mean_difference'])}, Cliff's delta={_fmt(t_vs_i['cliffs_delta'])} "
            f"({'supported' if causal_ok else 'not supported'})."
        )
    if max_residual is not None:
        observations.append(
            f"Exact conservation check across all completed trials: "
            f"max resource_ledger_residual={max_residual:.3e}."
        )

    limitations: list[str] = [
        (
            f"Evaluated over {n_pair} seeds and {budget['horizon_ticks']} ticks under a single "
            f"parameter regime ({hypothesis['treatment_preset_id']} vs "
            f"{hypothesis['control_preset_id']})."
        ),
        (
            "Finite-horizon statistical replication cannot prove asymptotic behavior "
            "in untested regimes."
        ),
        "Independent reimplementation (E4) is outside automated campaign scope.",
    ]
    if verdict == "rejected":
        next_exp = (
            "Null hypothesis was not rejected. Either accept the negative result as a valid null "
            "finding or increase seed count / horizon ticks in a pre-registered follow-up."
        )
    elif verdict == "inconclusive":
        next_exp = (
            "Treatment replicated against control (E2), but the midpoint intervention did not "
            "shift the primary metric as hypothesized. Test an earlier intervention tick or an "
            "alternative causal target metric."
        )
    elif evidence_level == "E2":
        next_exp = (
            "Paired control replicated (E2). Re-run with an active midpoint causal intervention "
            "arm or expanded seed count (6-8 seeds) to test E3 causal support."
        )
    else:
        next_exp = (
            "Both paired control and midpoint causal intervention supported the hypothesis (E3). "
            "Test generalization across longer horizons, alternative connectome/social parameters, "
            "or independent substrate variants."
        )

    summary = {
        "verdict": verdict,
        "evidence_level": evidence_level,
        "primary_passed": primary_ok,
        "causal_passed": causal_ok if t_vs_i is not None else None,
        "treatment_mean": t_mean,
        "control_mean": c_mean,
        "intervention_mean": t_vs_i["reference_mean"] if t_vs_i is not None else None,
        "cliffs_delta": delta,
        "p_value": p_val,
        "causal_cliffs_delta": t_vs_i["cliffs_delta"] if t_vs_i is not None else None,
        "conservation_max_residual": max_residual,
        "completed_trials": sum(1 for tr in trials if tr["status"] == "completed"),
    }
    report = {
        "observations": observations,
        "hypothesis": hypothesis,
        "limitations": limitations,
        "next_experiment": next_exp,
        "stats": {
            "treatment_vs_control": t_vs_c,
            "treatment_vs_intervention": t_vs_i,
            "conservation_max_residual": max_residual,
        },
    }
    return verdict, evidence_level, summary, report


def _fmt(val: Any) -> str:
    if val is None:
        return "n/a"
    try:
        return f"{float(val):.4g}"
    except (TypeError, ValueError):
        return str(val)


class ResearchAgentService:
    """Controller-owned autonomous hypothesis testing and verification service."""

    def __init__(self, controller: Controller) -> None:
        self.c = controller
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self._cancels: dict[str, threading.Event] = {}
        # Any campaigns left running by a prior controller crash are marked interrupted/failed.
        self.c.db.execute(
            "UPDATE research_campaigns SET status='cancelled', error='controller_restart', "
            "finished_at=? WHERE status IN ('queued', 'running')",
            (time.time(),),
        )

    def list_templates(self) -> list[dict[str, Any]]:
        return list_templates()

    def _row(self, campaign_id: str) -> dict[str, Any]:
        from alife_lab.service.controller import NotFound

        row = self.c.db.one("SELECT * FROM research_campaigns WHERE id=?", (campaign_id,))
        if row is None:
            raise NotFound(f"research campaign {campaign_id!r} not found")
        return dict(row)

    def _summary_from_row(self, r: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": str(r["id"]),
            "template_id": r["template_id"],
            "title": str(r["title"]),
            "substrate": str(r["substrate"]),
            "status": str(r["status"]),
            "verdict": r["verdict"],
            "evidence_level": r["evidence_level"],
            "discovery_id": r["discovery_id"],
            "progress_done": int(r["progress_done"]),
            "progress_total": int(r["progress_total"]),
            "created_at": float(r["created_at"]),
            "started_at": float(r["started_at"]) if r["started_at"] is not None else None,
            "finished_at": float(r["finished_at"]) if r["finished_at"] is not None else None,
            "error": r["error"],
        }

    def list_campaigns(self) -> list[dict[str, Any]]:
        rows = self.c.db.all("SELECT * FROM research_campaigns ORDER BY created_at DESC")
        return [self._summary_from_row(dict(r)) for r in rows]

    def get_campaign(self, campaign_id: str) -> dict[str, Any]:
        r = self._row(campaign_id)
        out = self._summary_from_row(r)
        trial_rows = self.c.db.all(
            "SELECT * FROM research_trials WHERE campaign_id=? ORDER BY created_at ASC, id ASC",
            (campaign_id,),
        )
        trials = [
            {
                "id": str(t["id"]),
                "seed": int(t["seed"]),
                "arm": str(t["arm"]),
                "preset_id": str(t["preset_id"]),
                "spec_hash": str(t["spec_hash"]),
                "horizon_ticks": int(t["horizon_ticks"]),
                "intervention_tick": (
                    int(t["intervention_tick"]) if t["intervention_tick"] is not None else None
                ),
                "intervention_kind": t["intervention_kind"],
                "status": str(t["status"]),
                "primary_value": (
                    float(t["primary_value"]) if t["primary_value"] is not None else None
                ),
                "conservation_residual": (
                    float(t["conservation_residual"])
                    if t["conservation_residual"] is not None
                    else None
                ),
                "elapsed_seconds": (
                    float(t["elapsed_seconds"]) if t["elapsed_seconds"] is not None else None
                ),
                "metrics": json.loads(t["metrics_json"]) if t["metrics_json"] else {},
            }
            for t in trial_rows
        ]
        out.update(
            hypothesis=json.loads(r["hypothesis_json"]) if r["hypothesis_json"] else {},
            budget=json.loads(r["budget_json"]) if r["budget_json"] else {},
            summary=json.loads(r["summary_json"]) if r["summary_json"] else {},
            report=json.loads(r["report_json"]) if r["report_json"] else {},
            trials=trials,
        )
        return out

    async def create_campaign(
        self,
        *,
        template_id: str | None = None,
        title: str | None = None,
        treatment_preset_id: str | None = None,
        control_preset_id: str | None = None,
        primary_metric: str | None = None,
        secondary_metrics: list[str] | None = None,
        expected_direction: str | None = None,
        intervention_kind: str | None = None,
        intervention_payload: dict[str, Any] | None = None,
        seeds: list[int] | None = None,
        horizon_ticks: int | None = None,
        max_walltime_seconds: float | None = None,
        max_runs: int | None = None,
        include_causal_intervention: bool | None = None,
    ) -> dict[str, Any]:
        """Validate declarative hypothesis + budget and launch background campaign execution."""
        from alife_lab.service.controller import ControllerError

        tpl: ResearchTemplate | None = None
        if template_id is not None:
            tpl = TEMPLATE_MAP.get(template_id)
            if tpl is None:
                raise ControllerError(f"unknown research template {template_id!r}")
            t_preset_id = treatment_preset_id or tpl.treatment_preset_id
            c_preset_id = control_preset_id or tpl.control_preset_id
            p_metric = primary_metric or tpl.primary_metric
            s_metrics = list(
                secondary_metrics if secondary_metrics is not None else tpl.secondary_metrics
            )
            direction = expected_direction or tpl.expected_direction
            i_kind = intervention_kind if intervention_kind is not None else tpl.intervention_kind
            i_payload = (
                dict(intervention_payload)
                if intervention_payload is not None
                else dict(tpl.intervention_payload)
            )
            use_seeds = list(seeds) if seeds is not None else list(tpl.default_seeds)
            horizon = int(horizon_ticks) if horizon_ticks is not None else int(tpl.default_horizon)
            use_causal = (
                bool(include_causal_intervention)
                if include_causal_intervention is not None
                else (i_kind is not None)
            )
            clean_title = (title or "").strip()[:200] or tpl.id
            null_key = tpl.null_hypothesis_key
            is_null = tpl.is_null_control
        else:
            if not treatment_preset_id or not control_preset_id or not primary_metric:
                raise ControllerError(
                    "custom campaign requires treatment_preset_id, control_preset_id, "
                    "and primary_metric"
                )
            t_preset_id = treatment_preset_id
            c_preset_id = control_preset_id
            p_metric = primary_metric
            s_metrics = list(secondary_metrics or [])
            direction = expected_direction or "greater"
            i_kind = intervention_kind
            i_payload = dict(intervention_payload or {})
            use_seeds = list(seeds) if seeds is not None else [101, 102, 103]
            horizon = int(horizon_ticks) if horizon_ticks is not None else 120
            use_causal = (
                bool(include_causal_intervention)
                if include_causal_intervention is not None
                else (i_kind is not None)
            )
            clean_title = (title or "").strip()[
                :200
            ] or f"{t_preset_id} vs {c_preset_id} ({p_metric})"
            null_key = None
            is_null = t_preset_id == c_preset_id

        if direction not in VALID_DIRECTIONS:
            raise ControllerError(f"expected_direction must be one of {VALID_DIRECTIONS}")

        t_preset = self.c.presets.get(t_preset_id)
        c_preset = self.c.presets.get(c_preset_id)
        if t_preset is None:
            raise ControllerError(f"unknown treatment preset {t_preset_id!r}")
        if c_preset is None:
            raise ControllerError(f"unknown control preset {c_preset_id!r}")
        substrate = t_preset.spec.experiment.substrate
        if c_preset.spec.experiment.substrate != substrate:
            raise ControllerError(
                f"treatment substrate ({substrate}) and control substrate "
                f"({c_preset.spec.experiment.substrate}) must match"
            )

        manifest = get_manifest(substrate)
        declared_metrics = {m.id for m in manifest.metrics}
        if p_metric not in declared_metrics:
            raise ControllerError(
                f"unknown primary_metric {p_metric!r} for substrate {substrate!r}"
            )
        s_metrics = [m for m in s_metrics if m in declared_metrics and m != p_metric]

        if use_causal and i_kind:
            if i_kind not in manifest.capabilities.intervention_types:
                raise ControllerError(
                    f"intervention {i_kind!r} is not supported by substrate {substrate!r}"
                )
        else:
            use_causal = False
            i_kind = None
            i_payload = {}

        # Deduplicate seeds while preserving order and enforcing bounds
        dedup_seeds: list[int] = []
        seen_s: set[int] = set()
        for raw_s in use_seeds:
            s_val = int(raw_s)
            if s_val < 0 or s_val >= 2**63:
                raise ControllerError(f"seed {s_val} out of valid range")
            if s_val not in seen_s:
                seen_s.add(s_val)
                dedup_seeds.append(s_val)
        if not (MIN_SEEDS <= len(dedup_seeds) <= MAX_SEEDS):
            raise ControllerError(
                f"seeds must contain {MIN_SEEDS}..{MAX_SEEDS} distinct integers "
                f"(got {len(dedup_seeds)})"
            )
        if not (MIN_HORIZON <= horizon <= MAX_HORIZON):
            raise ControllerError(
                f"horizon_ticks must be in {MIN_HORIZON}..{MAX_HORIZON} (got {horizon})"
            )
        walltime = float(max_walltime_seconds) if max_walltime_seconds is not None else 300.0
        if not (0.0 < walltime <= MAX_WALLTIME_SECONDS):
            raise ControllerError(
                f"max_walltime_seconds must be in (0, {int(MAX_WALLTIME_SECONDS)}] (got {walltime})"
            )
        runs_cap = int(max_runs) if max_runs is not None else MAX_RUNS_BUDGET
        if not (MIN_RUNS_BUDGET <= runs_cap <= MAX_RUNS_BUDGET):
            raise ControllerError(
                f"max_runs must be in {MIN_RUNS_BUDGET}..{MAX_RUNS_BUDGET} (got {runs_cap})"
            )

        arms_per_seed = 3 if use_causal else 2
        planned_total = len(dedup_seeds) * arms_per_seed
        if planned_total > runs_cap:
            raise ControllerError(
                f"planned trials ({planned_total}) exceed max_runs budget ({runs_cap})"
            )

        cid = "cmp_" + secrets.token_hex(8)
        now = time.time()
        hypothesis: dict[str, Any] = {
            "template_id": template_id,
            "treatment_preset_id": t_preset_id,
            "control_preset_id": c_preset_id,
            "primary_metric": p_metric,
            "secondary_metrics": s_metrics,
            "expected_direction": direction,
            "intervention_kind": i_kind,
            "intervention_payload": i_payload,
            "include_causal_intervention": use_causal,
            "null_hypothesis_key": null_key,
            "is_null_control": is_null,
        }
        budget: dict[str, Any] = {
            "seeds": dedup_seeds,
            "horizon_ticks": horizon,
            "max_walltime_seconds": walltime,
            "max_runs": runs_cap,
            "planned_trials": planned_total,
        }
        self.c.db.execute(
            "INSERT INTO research_campaigns("
            "id, template_id, title, substrate, hypothesis_json, budget_json, status, "
            "progress_done, progress_total, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                cid,
                template_id,
                clean_title,
                substrate,
                canonical_json(hypothesis),
                canonical_json(budget),
                "queued",
                0,
                planned_total,
                now,
            ),
        )
        cancel_ev = threading.Event()
        self._cancels[cid] = cancel_ev
        self.tasks[cid] = asyncio.create_task(
            self._run_campaign(
                cid=cid,
                title=clean_title,
                substrate=substrate,
                t_preset_spec=t_preset.spec,
                c_preset_spec=c_preset.spec,
                declared_metrics=declared_metrics,
                hypothesis=hypothesis,
                budget=budget,
                cancel_event=cancel_ev,
            )
        )
        return self.get_campaign(cid)

    async def _run_campaign(
        self,
        *,
        cid: str,
        title: str,
        substrate: str,
        t_preset_spec: ExperimentSpec,
        c_preset_spec: ExperimentSpec,
        declared_metrics: set[str],
        hypothesis: dict[str, Any],
        budget: dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        started_wall = time.time()
        started_mono = time.monotonic()
        deadline = started_mono + float(budget["max_walltime_seconds"])
        if not self.c._db_closed:
            self.c.db.execute(
                "UPDATE research_campaigns SET status='running', started_at=? WHERE id=? "
                "AND status='queued'",
                (started_wall, cid),
            )

        p_metric = str(hypothesis["primary_metric"])
        s_metrics = list(hypothesis.get("secondary_metrics") or [])
        req_metrics = [p_metric, *s_metrics, "resource_ledger_residual"]
        horizon = int(budget["horizon_ticks"])
        use_causal = bool(hypothesis["include_causal_intervention"])
        i_kind = hypothesis["intervention_kind"]
        i_payload = dict(hypothesis.get("intervention_payload") or {})

        schedule: list[tuple[int, str, str, ExperimentSpec]] = []
        for s in budget["seeds"]:
            schedule.append(
                (
                    int(s),
                    "treatment",
                    str(hypothesis["treatment_preset_id"]),
                    _build_trial_spec(
                        t_preset_spec,
                        seed=int(s),
                        horizon_ticks=horizon,
                        required_metrics=req_metrics,
                        declared_metrics=declared_metrics,
                    ),
                )
            )
            schedule.append(
                (
                    int(s),
                    "control",
                    str(hypothesis["control_preset_id"]),
                    _build_trial_spec(
                        c_preset_spec,
                        seed=int(s),
                        horizon_ticks=horizon,
                        required_metrics=req_metrics,
                        declared_metrics=declared_metrics,
                    ),
                )
            )
            if use_causal and i_kind:
                schedule.append(
                    (
                        int(s),
                        "intervention",
                        str(hypothesis["treatment_preset_id"]),
                        _build_trial_spec(
                            t_preset_spec,
                            seed=int(s),
                            horizon_ticks=horizon,
                            required_metrics=req_metrics,
                            declared_metrics=declared_metrics,
                        ),
                    )
                )

        recorded_trials: list[dict[str, Any]] = []
        done = 0
        try:
            for seed, arm, preset_id, trial_spec in schedule:
                if cancel_event.is_set():
                    self._finish_non_completed(cid, "cancelled", None)
                    return
                if time.monotonic() >= deadline:
                    self._finish_non_completed(
                        cid,
                        "budget_exceeded",
                        f"walltime budget ({budget['max_walltime_seconds']}s) exceeded",
                    )
                    return

                res = await asyncio.to_thread(
                    _run_single_trial,
                    substrate=substrate,
                    spec=trial_spec,
                    arm=arm,
                    horizon_ticks=horizon,
                    primary_metric=p_metric,
                    intervention_kind=i_kind if arm == "intervention" else None,
                    intervention_payload=i_payload if arm == "intervention" else {},
                    cancel_event=cancel_event,
                    deadline_monotonic=deadline,
                )
                if res["status"] == "cancelled" or cancel_event.is_set():
                    self._finish_non_completed(cid, "cancelled", None)
                    return
                if res["status"] == "budget_exceeded":
                    self._finish_non_completed(
                        cid,
                        "budget_exceeded",
                        f"walltime budget ({budget['max_walltime_seconds']}s) exceeded",
                    )
                    return

                tid = "trl_" + secrets.token_hex(8)
                trial_row = {
                    "id": tid,
                    "campaign_id": cid,
                    "seed": seed,
                    "arm": arm,
                    "preset_id": preset_id,
                    "spec_hash": trial_spec.digest(),
                    "horizon_ticks": horizon,
                    "intervention_tick": res.get("intervention_tick"),
                    "intervention_kind": i_kind if arm == "intervention" else None,
                    "status": "completed",
                    "metrics": res["metrics"],
                    "primary_value": res["primary_value"],
                    "conservation_residual": res["conservation_residual"],
                    "elapsed_seconds": res["elapsed_seconds"],
                }
                recorded_trials.append(trial_row)
                done += 1
                if self.c._db_closed:
                    return
                with self.c.db.transaction() as conn:
                    conn.execute(
                        "INSERT INTO research_trials("
                        "id, campaign_id, seed, arm, preset_id, spec_hash, horizon_ticks, "
                        "intervention_tick, intervention_kind, status, metrics_json, "
                        "primary_value, conservation_residual, elapsed_seconds, created_at"
                        ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            tid,
                            cid,
                            seed,
                            arm,
                            preset_id,
                            trial_row["spec_hash"],
                            horizon,
                            trial_row["intervention_tick"],
                            trial_row["intervention_kind"],
                            "completed",
                            canonical_json(res["metrics"]),
                            trial_row["primary_value"],
                            trial_row["conservation_residual"],
                            trial_row["elapsed_seconds"],
                            time.time(),
                        ),
                    )
                    conn.execute(
                        "UPDATE research_campaigns SET progress_done=? WHERE id=?",
                        (done, cid),
                    )

            if cancel_event.is_set() or self.c._db_closed:
                self._finish_non_completed(cid, "cancelled", None)
                return

            verdict, evidence_level, summary, report = evaluate_campaign(
                hypothesis=hypothesis,
                budget=budget,
                trials=recorded_trials,
            )
            anchor_spec = _build_trial_spec(
                t_preset_spec,
                seed=int(budget["seeds"][0]),
                horizon_ticks=horizon,
                required_metrics=req_metrics,
                declared_metrics=declared_metrics,
            )
            disc = self.c.discoveries.register_research_campaign(
                campaign_id=cid,
                title=title,
                substrate=substrate,
                treatment_spec=anchor_spec,
                horizon_ticks=horizon,
                verdict=verdict,
                evidence_level=evidence_level,
                hypothesis=hypothesis,
                budget=budget,
                report=report,
            )
            if not self.c._db_closed:
                self.c.db.execute(
                    "UPDATE research_campaigns SET status='completed', verdict=?, "
                    "evidence_level=?, discovery_id=?, summary_json=?, report_json=?, "
                    "finished_at=? WHERE id=? AND status='running'",
                    (
                        verdict,
                        evidence_level,
                        str(disc["id"]),
                        canonical_json(summary),
                        canonical_json(report),
                        time.time(),
                        cid,
                    ),
                )
        except asyncio.CancelledError:
            self._finish_non_completed(cid, "cancelled", None)
        except Exception as exc:
            self._finish_non_completed(cid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            self._cancels.pop(cid, None)

    def _finish_non_completed(self, cid: str, status: str, error: str | None) -> None:
        if self.c._db_closed:
            return
        self.c.db.execute(
            "UPDATE research_campaigns SET status=?, error=?, finished_at=? "
            "WHERE id=? AND status IN ('queued', 'running')",
            (status, error, time.time(), cid),
        )

    async def cancel_campaign(self, campaign_id: str) -> dict[str, Any]:
        row = self._row(campaign_id)
        ev = self._cancels.get(campaign_id)
        if ev is not None:
            ev.set()
        if row["status"] in ("queued", "running"):
            self.c.db.execute(
                "UPDATE research_campaigns SET status='cancelled', finished_at=? "
                "WHERE id=? AND status IN ('queued', 'running')",
                (time.time(), campaign_id),
            )
        task = self.tasks.get(campaign_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
        return self.get_campaign(campaign_id)

    async def shutdown(self) -> None:
        """Cancel and await active research campaign tasks before closing SQLite."""
        for ev in list(self._cancels.values()):
            ev.set()
        active = [t for t in self.tasks.values() if not t.done()]
        for t in active:
            t.cancel()
        if active:
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(
                    asyncio.gather(*active, return_exceptions=True),
                    timeout=3.0,
                )
