"""Browser-operated Autonomous Research Agent Loop (ADR 0060 + Phase 2 v2 paired-gated scoring).

Executes declarative, budget-bounded paired-control + midpoint causal-intervention
campaigns strictly over validated allow-listed presets, metrics, and tick-boundary
interventions (zero arbitrary code execution or shell calls). Supports both fresh
multi-seed runs and checkpoint-anchored counterfactual campaigns. All outcomes —
validated, inconclusive, and rejected — are persisted to SQLite and registered in
the ``DiscoveryLedger`` to prevent cherry-picking.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from alife_lab.analysis import stats
from alife_lab.artifacts.store import decode_checkpoint
from alife_lab.core.hashing import canonical_json
from alife_lab.core.spec import ExperimentSpec
from alife_lab.substrates import get_adapter, get_manifest

if TYPE_CHECKING:
    from alife_lab.service.controller import Controller

SCORING_RULE_VERSION = "v2_paired_conservation_gated"
CONSERVATION_THRESHOLD = 1e-6
MIN_PAIRED_FOR_PROMOTION = 3

VALID_DIRECTIONS = ("greater", "less", "two_sided")
MIN_SEEDS = 2
MAX_SEEDS = 12
MIN_HORIZON = 20
MAX_HORIZON = 2000
MAX_WALLTIME_SECONDS = 1800.0
MIN_RUNS_BUDGET = 2
MAX_RUNS_BUDGET = 36

CUMULATIVE_METRICS: frozenset[str] = frozenset(
    {
        "altruistic_transfers",
        "trade_count",
        "ruin_rediscoveries",
        "ruin_excavations",
        "sanction_events",
        "structures_built",
        "food_harvested",
        "total_births",
        "total_deaths",
        "births",
        "deaths",
    }
)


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
        control_preset_id="civilization_world_connectome_worm_shuffled",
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
        id="civ_ruins_renaissance",
        title_key="agent.tpl.civ_ruins_renaissance.title",
        description_key="agent.tpl.civ_ruins_renaissance.description",
        null_hypothesis_key="agent.tpl.civ_ruins_renaissance.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_endless",
        control_preset_id="civilization_world_no_ruins",
        primary_metric="ruin_rediscoveries",
        secondary_metrics=("active_ruins", "knowledge_diversity"),
        expected_direction="greater",
        intervention_kind="erase_ruin_inscriptions",
        intervention_payload={},
        default_seeds=(101, 102, 103),
        default_horizon=320,
        is_null_control=False,
    ),
    ResearchTemplate(
        id="civ_neuro_polities_survival",
        title_key="agent.tpl.civ_neuro_polities_survival.title",
        description_key="agent.tpl.civ_neuro_polities_survival.description",
        null_hypothesis_key="agent.tpl.civ_neuro_polities_survival.null",
        substrate="civilization_world",
        treatment_preset_id="civilization_world_neuro_polities",
        control_preset_id="civilization_world_connectome_worm_shuffled",
        primary_metric="population",
        secondary_metrics=("brain_synchrony", "altruistic_transfers"),
        expected_direction="greater",
        intervention_kind="abolish_norms",
        intervention_payload={"enabled": False},
        default_seeds=(101, 102, 103),
        default_horizon=160,
        is_null_control=False,
    ),
    ResearchTemplate(
        id="cultural_division_of_labor",
        title_key="agent.tpl.cultural_division_of_labor.title",
        description_key="agent.tpl.cultural_division_of_labor.description",
        null_hypothesis_key="agent.tpl.cultural_division_of_labor.null",
        substrate="cultural_world",
        treatment_preset_id="cultural_world_exchange",
        control_preset_id="cultural_world_no_exchange_control",
        primary_metric="division_of_labor_index",
        secondary_metrics=("trade_count", "specialization_index"),
        expected_direction="greater",
        intervention_kind="forbid_exchange",
        intervention_payload={"forbid": True},
        default_seeds=(101, 102, 103),
        default_horizon=160,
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


def _reseed_restored_state(state: Any, seed: int) -> None:
    """Deterministically reseed a restored checkpoint's RNG stream(s) for counterfactual forks."""
    rngs = getattr(state, "rngs", None)
    if isinstance(rngs, dict) and rngs:
        names = sorted(rngs.keys())
        ss = np.random.SeedSequence([int(seed), 0xC0FFEE])
        children = ss.spawn(len(names))
        for name, child in zip(names, children, strict=True):
            rngs[name] = np.random.Generator(np.random.PCG64(child))
    elif hasattr(state, "rng") and isinstance(state.rng, np.random.Generator):
        state.rng = np.random.Generator(np.random.PCG64(int(seed)))


def _run_single_trial(
    *,
    substrate: str,
    spec: ExperimentSpec,
    seed: int,
    arm: str,
    horizon_ticks: int,
    primary_metric: str,
    has_conservation: bool,
    intervention_kind: str | None,
    intervention_payload: dict[str, Any],
    checkpoint_payload: dict[str, Any] | None,
    cancel_event: threading.Event,
    deadline_monotonic: float,
) -> dict[str, Any]:
    """Run one deterministic trial synchronously inside a worker thread (no DB writes)."""
    t0 = time.perf_counter()
    ad = get_adapter(substrate)
    if checkpoint_payload is not None and arm in ("treatment", "intervention"):
        state = ad.deserialize_state(checkpoint_payload, spec)
        _reseed_restored_state(state, seed)
    else:
        state = ad.initialize(spec)

    applied_tick: int | None = None
    mid = max(1, horizon_ticks // 2)
    mid_primary_value: float | None = None
    max_residual: float = 0.0
    first_violation_tick: int | None = None
    check_every = 1 if horizon_ticks <= 250 else 2

    for step_idx in range(1, horizon_ticks + 1):
        if step_idx % 8 == 0 or step_idx == 1:
            if cancel_event.is_set():
                return {"status": "cancelled", "elapsed_seconds": time.perf_counter() - t0}
            if time.monotonic() >= deadline_monotonic:
                return {"status": "budget_exceeded", "elapsed_seconds": time.perf_counter() - t0}
        state = ad.step(state, spec)
        if step_idx == mid:
            mid_m = ad.metrics(state, spec)
            mv = mid_m.get(primary_metric)
            if isinstance(mv, (int, float)) and math.isfinite(float(mv)):
                mid_primary_value = float(mv)
            if has_conservation:
                rv = mid_m.get("resource_ledger_residual")
                if isinstance(rv, (int, float)) and math.isfinite(float(rv)):
                    rf = float(rv)
                    if rf > max_residual:
                        max_residual = rf
                    if rf > CONSERVATION_THRESHOLD and first_violation_tick is None:
                        first_violation_tick = int(getattr(state, "tick", step_idx))
            if arm == "intervention" and intervention_kind:
                state, _receipt = ad.apply_intervention(
                    state, spec, intervention_kind, dict(intervention_payload)
                )
                applied_tick = int(getattr(state, "tick", step_idx))
        elif has_conservation and (step_idx % check_every == 0 or step_idx == horizon_ticks):
            step_m = ad.metrics(state, spec)
            rv = step_m.get("resource_ledger_residual")
            if isinstance(rv, (int, float)) and math.isfinite(float(rv)):
                rf = float(rv)
                if rf > max_residual:
                    max_residual = rf
                if rf > CONSERVATION_THRESHOLD and first_violation_tick is None:
                    first_violation_tick = int(getattr(state, "tick", step_idx))

    raw_metrics = ad.metrics(state, spec)
    clean_metrics: dict[str, float | None] = {
        str(k): (float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None)
        for k, v in raw_metrics.items()
    }
    primary_val = clean_metrics.get(primary_metric)
    final_res = clean_metrics.get("resource_ledger_residual")
    if final_res is not None:
        if final_res > max_residual:
            max_residual = final_res
        if final_res > CONSERVATION_THRESHOLD and first_violation_tick is None:
            first_violation_tick = int(getattr(state, "tick", horizon_ticks))
    residual_out: float | None = max_residual if has_conservation else final_res

    return {
        "status": "completed",
        "metrics": clean_metrics,
        "primary_value": primary_val,
        "mid_primary_value": mid_primary_value,
        "conservation_residual": residual_out,
        "first_violation_tick": first_violation_tick,
        "intervention_tick": applied_tick,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def _paired_sign_flip_test(diffs: list[float], seed: int = 0) -> dict[str, Any]:
    """Two-sided exact (n <= 16) or Monte Carlo paired sign-flip permutation test."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"p_value": None, "method": "undefined", "permutations": 0}
    observed = abs(float(arr.mean()))
    tol = 1e-12 * max(1.0, observed)
    if n <= 16:
        total = 1 << n
        count = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            m_val = abs(float(np.dot(arr, signs)) / n)
            if m_val >= observed - tol:
                count += 1
        return {"p_value": count / total, "method": "exact_sign_flip", "permutations": total}
    mc = 20_000
    rng = np.random.default_rng(seed)
    signs_mat = rng.choice((-1.0, 1.0), size=(mc, n))
    means = np.abs((signs_mat @ arr) / n)
    count = int(np.sum(means >= observed - tol))
    return {
        "p_value": (count + 1) / (mc + 1),
        "method": "monte_carlo_sign_flip",
        "permutations": mc,
        "seed": seed,
    }


def _paired_bootstrap_ci95(
    diffs: list[float], n_boot: int = 10_000, seed: int = 0
) -> list[float] | None:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def _paired_compare(x: list[float], y: list[float], seed: int) -> dict[str, Any]:
    """Strict seed-paired comparison with sign-flip permutation test, paired CI, and Cliff's d."""
    n = min(len(x), len(y))
    xp = x[:n]
    yp = y[:n]
    diffs = [a - b for a, b in zip(xp, yp, strict=True)]
    dx = stats.describe(xp)
    dy = stats.describe(yp)
    perm = _paired_sign_flip_test(diffs, seed=seed)
    ci = _paired_bootstrap_ci95(diffs, seed=seed)
    mean_diff = float(np.mean(diffs)) if diffs else None
    return {
        "mean_difference": mean_diff,
        "mean_difference_ci95": ci,
        "ci_method": "paired percentile bootstrap, 10000 resamples, fixed seed",
        "cliffs_delta": stats.cliffs_delta(xp, yp),
        "permutation": perm,
        "p_value": perm.get("p_value"),
        "n_treatment": dx["n"],
        "n_reference": dy["n"],
        "paired_count": n,
        "treatment": dx,
        "reference": dy,
        "treatment_mean": dx["mean"],
        "treatment_sd": dx["sd"],
        "reference_mean": dy["mean"],
        "reference_sd": dy["sd"],
    }


def _direction_matches(
    diff: float, delta: float, expected_direction: str, min_effect: float
) -> bool:
    if expected_direction == "greater":
        return diff > 0.0 and delta >= min_effect
    if expected_direction == "less":
        return diff < 0.0 and delta <= -min_effect
    return abs(delta) >= min_effect


def _paired_p_threshold(n: int) -> float:
    if n <= 0:
        return 0.0
    if n <= 4:
        # Two-sided exact sign-flip minimum attainable p is 2 / 2^n (0.25 at n=3, 0.125 at n=4).
        return max(0.10, (2.0 / float(1 << n)) + 1e-9)
    return 0.10


def _check_paired_comparison(
    comp: dict[str, Any],
    expected_direction: str,
    n: int,
    *,
    min_effect: float = 0.33,
    small_n_effect: float = 0.67,
) -> bool:
    diff = comp.get("mean_difference")
    delta = comp.get("cliffs_delta")
    p_val = comp.get("p_value")
    if diff is None or delta is None or p_val is None or n < MIN_SEEDS:
        return False
    if abs(float(diff)) <= 1e-9:
        return False
    req_delta = small_n_effect if n <= 3 else min_effect
    if not _direction_matches(float(diff), float(delta), expected_direction, req_delta):
        return False
    return float(p_val) <= _paired_p_threshold(n)


def evaluate_campaign(
    *,
    hypothesis: dict[str, Any],
    budget: dict[str, Any],
    trials: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    """Evaluate trial results with strict seed pairing and conservation gating."""
    expected_dir = str(hypothesis["expected_direction"])
    metric = str(hypothesis["primary_metric"])
    is_cumulative = metric in CUMULATIVE_METRICS
    seeds: list[int] = [int(s) for s in (budget.get("seeds") or [])]

    # Index completed trials strictly by (seed, arm)
    by_seed_arm: dict[tuple[int, str], dict[str, Any]] = {}
    for tr in trials:
        if tr.get("status") == "completed":
            by_seed_arm[(int(tr["seed"]), str(tr["arm"]))] = tr

    missing_t: list[int] = []
    missing_c: list[int] = []
    t_paired: list[float] = []
    c_paired: list[float] = []
    t_causal_paired: list[float] = []
    i_causal_paired: list[float] = []
    seed_pairs: list[dict[str, Any]] = []

    for s in seeds:
        tr_t = by_seed_arm.get((s, "treatment"))
        tr_c = by_seed_arm.get((s, "control"))
        tr_i = by_seed_arm.get((s, "intervention"))

        t_val = (
            float(tr_t["primary_value"])
            if tr_t is not None and tr_t.get("primary_value") is not None
            else None
        )
        c_val = (
            float(tr_c["primary_value"])
            if tr_c is not None and tr_c.get("primary_value") is not None
            else None
        )
        i_val = (
            float(tr_i["primary_value"])
            if tr_i is not None and tr_i.get("primary_value") is not None
            else None
        )

        if t_val is None:
            missing_t.append(s)
        if c_val is None:
            missing_c.append(s)

        delta_tc: float | None = None
        if t_val is not None and c_val is not None:
            t_paired.append(t_val)
            c_paired.append(c_val)
            delta_tc = t_val - c_val

        # For cumulative counters, measure post-intervention delta val(T) - val(mid) so pre-split
        # counts before the midpoint intervention do not dilute the causal effect.
        delta_ti: float | None = None
        if t_val is not None and i_val is not None:
            t_mid = tr_t.get("mid_primary_value") if tr_t is not None else None
            i_mid = tr_i.get("mid_primary_value") if tr_i is not None else None
            if is_cumulative and t_mid is not None and i_mid is not None:
                t_eff = t_val - float(t_mid)
                i_eff = i_val - float(i_mid)
            else:
                t_eff = t_val
                i_eff = i_val
            t_causal_paired.append(t_eff)
            i_causal_paired.append(i_eff)
            delta_ti = t_eff - i_eff

        seed_pairs.append(
            {
                "seed": s,
                "treatment": t_val,
                "control": c_val,
                "intervention": i_val,
                "delta": delta_tc,
                "intervention_delta": delta_ti,
            }
        )

    # Conservation gate across all completed trials (per-tick max residual)
    residuals = [
        float(tr["conservation_residual"])
        for tr in trials
        if tr.get("status") == "completed" and tr.get("conservation_residual") is not None
    ]
    max_residual = max(residuals) if residuals else 0.0
    conservation_ok = max_residual <= CONSERVATION_THRESHOLD
    violation_ticks = [
        int(tr["first_violation_tick"])
        for tr in trials
        if tr.get("status") == "completed" and tr.get("first_violation_tick") is not None
    ]
    first_violation_tick: int | None = min(violation_ticks) if violation_ticks else None

    paired_count = len(t_paired)
    t_vs_c = _paired_compare(t_paired, c_paired, seed=0)
    t_vs_i = _paired_compare(t_causal_paired, i_causal_paired, seed=1) if i_causal_paired else None

    primary_ok = _check_paired_comparison(t_vs_c, expected_dir, paired_count)
    t_vs_c["passed"] = primary_ok

    causal_n = len(i_causal_paired)
    causal_ok = (
        t_vs_i is not None
        and causal_n >= MIN_PAIRED_FOR_PROMOTION
        and _check_paired_comparison(
            t_vs_i, expected_dir, causal_n, min_effect=0.33, small_n_effect=0.33
        )
    )
    if t_vs_i is not None:
        t_vs_i["passed"] = causal_ok
        t_vs_i["post_intervention_delta_mode"] = bool(is_cumulative)

    # Verdict & Evidence Level with strict conservation + paired_count >= 3 gates
    if not conservation_ok:
        verdict = "inconclusive"
        evidence_level = "E0"
    elif not primary_ok:
        verdict = "rejected"
        evidence_level = "E1"
    elif paired_count < MIN_PAIRED_FOR_PROMOTION:
        # Block E2/E3 promotion with fewer than 3 paired seeds
        verdict = "inconclusive"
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

    # Build clean bilingual JA / EN reports (friendly everyday Japanese, no raw spec jargon)
    horizon = int(budget["horizon_ticks"])
    t_mean = t_vs_c["treatment_mean"]
    c_mean = t_vs_c["reference_mean"]
    delta = t_vs_c["cliffs_delta"]
    p_val = t_vs_c["p_value"]

    en_obs: list[str] = [
        (
            f"Seed-paired comparison across {paired_count} seed(s) at tick {horizon}: "
            f"treatment mean={_fmt(t_mean)}, control mean={_fmt(c_mean)}, "
            f"paired mean difference={_fmt(t_vs_c['mean_difference'])}, "
            f"effect size={_fmt(delta)}, sign-flip p={_fmt(p_val)}."
        )
    ]
    ja_obs: list[str] = [
        (
            f"同じ乱数シード {paired_count} 組での比較（{horizon} ステップ時点）："
            f"試した条件の平均={_fmt(t_mean)}、比較用の平均={_fmt(c_mean)}、"
            f"シードごとの平均差={_fmt(t_vs_c['mean_difference'])}、"
            f"効果の大きさ={_fmt(delta)}、偶然で起きる確率 p={_fmt(p_val)}。"
        )
    ]
    if t_vs_i is not None:
        mode_note_en = " (post-intervention delta)" if is_cumulative else ""
        mode_note_ja = "（変化後の増分のみを比較）" if is_cumulative else ""
        en_obs.append(
            f"Midpoint intervention check at tick {horizon // 2}{mode_note_en}: "
            f"intervened mean={_fmt(t_vs_i['reference_mean'])}, "
            f"paired shift={_fmt(t_vs_i['mean_difference'])}, "
            f"effect size={_fmt(t_vs_i['cliffs_delta'])}, p={_fmt(t_vs_i['p_value'])} "
            f"({'supported' if causal_ok else 'not supported'})."
        )
        ja_obs.append(
            f"途中（{horizon // 2} ステップ）で条件を変えた確認{mode_note_ja}："
            f"変更後の平均={_fmt(t_vs_i['reference_mean'])}、"
            f"同じシードどうしの差={_fmt(t_vs_i['mean_difference'])}、"
            f"効果の大きさ={_fmt(t_vs_i['cliffs_delta'])}、p={_fmt(t_vs_i['p_value'])}"
            f"（{'因果的な裏付けあり' if causal_ok else '十分な変化なし'}）。"
        )
    if residuals:
        en_obs.append(
            f"Resource conservation check across all ticks: "
            f"max drift={max_residual:.3e} ({'passed' if conservation_ok else 'FAILED'})."
        )
        ja_obs.append(
            f"全ステップの資源バランス確認：最大ズレ={max_residual:.3e}"
            f"（{'正常範囲内' if conservation_ok else '異常あり・判定保留'}）。"
        )

    en_lims: list[str] = [
        (
            f"Evaluated over {paired_count} paired seed(s) and {horizon} ticks "
            "under one parameter setup."
        ),
        "Finite-horizon replication does not guarantee identical outcomes in untested regimes.",
        "Independent reimplementation checks remain outside automated verification.",
    ]
    ja_lims: list[str] = [
        f"今回の検証は {paired_count} 組のシード・{horizon} ステップでの結果です。",
        "さらに長い時間や別の設定でも同じ傾向が続くかは、追加の実験で確かめる必要があります。",
        "別の計算エンジンによる独立再現は、自動検証の範囲外です。",
    ]

    if not conservation_ok:
        en_summary = (
            f"Promotion blocked ({evidence_level}): resource conservation drift "
            f"({max_residual:.3e}) exceeded 1e-6."
        )
        ja_summary = (
            f"判定を保留しました（{evidence_level}）：資源バランスのズレ（{max_residual:.3e}）が"
            "許容範囲を超えたため、結果を確定できません。"
        )
        en_next = (
            "Inspect the conservation violation tick and fix numerical drift before re-testing."
        )
        ja_next = "資源のズレが発生したステップを点検し、原因を取り除いてから再検証してください。"
    elif verdict == "rejected":
        en_summary = (
            f"Hypothesis not supported ({evidence_level}): no consistent paired advantage "
            "over the control world."
        )
        ja_summary = (
            f"仮説は支持されませんでした（{evidence_level}）：比較用の世界とのあいだに、"
            "一貫した差は見られませんでした。"
        )
        en_next = (
            "Record this negative result honestly, or test a longer observation window "
            "with more seeds."
        )
        ja_next = (
            "差が出なかった結果も大切な知見として記録されました。必要ならシード数や"
            "観察ステップを増やして改めて試せます。"
        )
    elif paired_count < MIN_PAIRED_FOR_PROMOTION:
        en_summary = (
            f"Inconclusive ({evidence_level}): at least 3 paired seeds are required to confirm "
            f"a finding (only {paired_count} completed)."
        )
        ja_summary = (
            f"判定保留（{evidence_level}）：結果を確定するには 3 組以上のペア比較が必要です"
            f"（今回は {paired_count} 組）。"
        )
        en_next = "Re-run this campaign with at least 3 seeds (recommended: 4–6 seeds)."
        ja_next = "シード数を 3 以上（おすすめは 4〜6）に増やして再実行してください。"
    elif verdict == "inconclusive":
        en_summary = (
            f"Partially supported ({evidence_level}): paired control replicated, but the midpoint "
            "intervention did not consistently shift the outcome."
        )
        ja_summary = (
            f"一部のみ確認（{evidence_level}）：比較用との差は再現しましたが、"
            "途中で条件を変えたときの変化が十分ではありませんでした。"
        )
        en_next = "Try a longer horizon or an alternative intervention to isolate the mechanism."
        ja_next = "観察ステップを延ばすか、別の途中変更を試して仕組みをさらに絞り込んでください。"
    elif evidence_level == "E2":
        en_summary = (
            f"Validated across paired seeds ({evidence_level}): consistent directional difference "
            "with exact resource conservation."
        )
        ja_summary = (
            f"複数シードで再現を確認しました（{evidence_level}）：資源バランスを保ったまま、"
            "比較用の世界との一貫した差が確認できました。"
        )
        en_next = "Enable the midpoint intervention arm to test direct causal support."
        ja_next = (
            "途中で条件を変える確認を有効にして再実行すると、さらに強い因果的な裏付けを"
            "確かめられます。"
        )
    else:
        en_summary = (
            f"Validated with causal support ({evidence_level}): both paired control and midpoint "
            "intervention confirmed the hypothesis under exact conservation."
        )
        ja_summary = (
            f"因果的な裏付けまで確認しました（{evidence_level}）：比較用との再現差と、"
            "途中変更による変化の両方が、資源バランス正常のもとで確認されました。"
        )
        en_next = (
            "Test generalization across longer horizons (500+ ticks) or alternative world presets."
        )
        ja_next = (
            "より長い観察時間（500 ステップ以上）や別の世界設定でも同じ現象が成り立つか"
            "広げてみましょう。"
        )

    report_i18n: dict[str, dict[str, Any]] = {
        "ja": {
            "summary": ja_summary,
            "observations": ja_obs,
            "limitations": ja_lims,
            "next_experiment": ja_next,
        },
        "en": {
            "summary": en_summary,
            "observations": en_obs,
            "limitations": en_lims,
            "next_experiment": en_next,
        },
    }

    summary = {
        "scoring_rule_version": SCORING_RULE_VERSION,
        "verdict": verdict,
        "evidence_level": evidence_level,
        "paired_count": paired_count,
        "missing_treatment_seeds": missing_t,
        "missing_control_seeds": missing_c,
        "primary_passed": primary_ok,
        "causal_passed": causal_ok if t_vs_i is not None else None,
        "treatment_mean": t_mean,
        "control_mean": c_mean,
        "intervention_mean": t_vs_i["reference_mean"] if t_vs_i is not None else None,
        "cliffs_delta": delta,
        "p_value": p_val,
        "causal_cliffs_delta": t_vs_i["cliffs_delta"] if t_vs_i is not None else None,
        "max_conservation_residual": max_residual,
        "conservation_max_residual": max_residual,
        "conservation_ok": conservation_ok,
        "first_violation_tick": first_violation_tick,
        "completed_trials": sum(1 for tr in trials if tr["status"] == "completed"),
    }
    report = {
        "scoring_rule_version": SCORING_RULE_VERSION,
        "paired_count": paired_count,
        "missing_treatment_seeds": missing_t,
        "missing_control_seeds": missing_c,
        "seed_pairs": seed_pairs,
        "max_conservation_residual": max_residual,
        "conservation_ok": conservation_ok,
        "first_violation_tick": first_violation_tick,
        "report_i18n": report_i18n,
        # Legacy fields preserved for backward compatibility
        "observations": en_obs,
        "hypothesis": hypothesis,
        "limitations": en_lims,
        "next_experiment": en_next,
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
        # Any campaigns left running by a prior controller crash are marked cancelled.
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

    def _load_checkpoint_payload(
        self, source_run_id: str | None, source_checkpoint_id: str | None, substrate: str
    ) -> dict[str, Any] | None:
        if not source_checkpoint_id:
            return None
        from alife_lab.service.controller import ControllerError

        if source_run_id:
            row = self.c.db.one(
                "SELECT * FROM checkpoints WHERE id=? AND run_id=?",
                (source_checkpoint_id, source_run_id),
            )
        else:
            row = self.c.db.one("SELECT * FROM checkpoints WHERE id=?", (source_checkpoint_id,))
        if row is None:
            raise ControllerError(f"checkpoint {source_checkpoint_id!r} not found", "not_found")
        rid = str(row["run_id"])
        logical = str(row["logical_path"])
        if not self.c.store.verify(rid, logical, str(row["sha256"])):
            raise ControllerError("checkpoint failed checksum verification")
        raw = self.c.store.resolve(rid, logical).read_bytes()
        payload = decode_checkpoint(raw)
        if str(payload.get("meta", {}).get("substrate", substrate)) != substrate:
            return None
        return payload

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
        source_run_id: str | None = None,
        source_checkpoint_id: str | None = None,
        base_spec_override: dict[str, Any] | None = None,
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

        t_base_spec = t_preset.spec
        c_base_spec = c_preset.spec
        substrate = t_base_spec.experiment.substrate
        if c_base_spec.experiment.substrate != substrate:
            raise ControllerError(
                f"treatment substrate ({substrate}) and control substrate "
                f"({c_base_spec.experiment.substrate}) must match"
            )

        # Optional run-origin ExperimentSpec override (e.g. from Watcher alert investigation)
        if base_spec_override is not None:
            try:
                override_raw = (
                    base_spec_override
                    if "experiment" in base_spec_override
                    else {"schema_version": 1, "experiment": base_spec_override}
                )
                override_spec = ExperimentSpec.model_validate(override_raw)
            except Exception as exc:
                raise ControllerError(f"invalid base_spec_override: {exc}") from exc
            if override_spec.experiment.substrate == substrate:
                t_base_spec = override_spec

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

        # Optional historical checkpoint for counterfactual branching
        checkpoint_payload = self._load_checkpoint_payload(
            source_run_id, source_checkpoint_id, substrate
        )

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
            "source_run_id": source_run_id,
            "source_checkpoint_id": source_checkpoint_id,
            "used_base_spec_override": base_spec_override is not None,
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
                t_preset_spec=t_base_spec,
                c_preset_spec=c_base_spec,
                declared_metrics=declared_metrics,
                hypothesis=hypothesis,
                budget=budget,
                checkpoint_payload=checkpoint_payload,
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
        checkpoint_payload: dict[str, Any] | None,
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
        has_conservation = "resource_ledger_residual" in declared_metrics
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
                    seed=seed,
                    arm=arm,
                    horizon_ticks=horizon,
                    primary_metric=p_metric,
                    has_conservation=has_conservation,
                    intervention_kind=i_kind if arm == "intervention" else None,
                    intervention_payload=i_payload if arm == "intervention" else {},
                    checkpoint_payload=checkpoint_payload,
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
                    "mid_primary_value": res.get("mid_primary_value"),
                    "conservation_residual": res["conservation_residual"],
                    "first_violation_tick": res.get("first_violation_tick"),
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
