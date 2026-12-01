"""Long-horizon passive anomaly & phase-transition watcher (ADR 0061).

Observes streamed metric rows from running workers with O(1) bounded memory per
run, never mutating simulation state. When phase transitions or anomalies occur
(population collapse, era transition, ruin rediscovery, technological leap,
polity shift, or robust z-score metric anomaly), persists an alert in SQLite,
triggers a bounded protected ``milestone`` checkpoint bookmark, and supports
one-click causal investigation via the Autonomous Research Agent (ADR 0060).
"""

from __future__ import annotations

import contextlib
import json
import math
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from alife_lab.core.hashing import canonical_json

if TYPE_CHECKING:
    from alife_lab.service.controller import Controller

ANOMALY_METRICS = ("mean_energy", "brain_synchrony", "alive_cell_count", "mass")
MAX_TRACKED_RUNS = 128


@dataclass
class _RunWatchState:
    ticks_seen: int = 0
    last_values: dict[str, float] = field(default_factory=dict)
    rolling_pop: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    max_depth_seen: float = 0.0
    anomaly_history: dict[str, deque[float]] = field(
        default_factory=lambda: {m: deque(maxlen=60) for m in ANOMALY_METRICS}
    )
    last_alert_tick: dict[str, int] = field(default_factory=dict)
    last_milestone_tick: int = -(10**9)
    milestones_triggered: int = 0


def _extract_values(row: dict[str, Any]) -> tuple[int, dict[str, float]]:
    tick = int(row.get("tick", 0))
    raw = row.get("values")
    src = raw if isinstance(raw, dict) else row
    vals: dict[str, float] = {}
    for k, v in src.items():
        if k in ("tick", "values", "post_intervention"):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if math.isfinite(fv):
                vals[str(k)] = fv
    return tick, vals


def _robust_z_score(history: deque[float], cur: float) -> tuple[float, float]:
    """Return ``(robust_z, median)`` against rolling history without dividing by zero."""
    arr = np.asarray(history, dtype=np.float64)
    med = float(np.median(arr))
    abs_dev = np.abs(arr - med)
    mad = float(np.median(abs_dev))
    diff = abs(cur - med)
    if mad > 1e-12:
        return float(diff / (1.4826 * mad)), med
    std = float(np.std(arr))
    if std > 1e-12:
        return float(diff / std), med
    if diff > max(1e-3, 0.20 * max(1.0, abs(med))):
        return 10.0, med
    return 0.0, med


class LongHorizonWatcher:
    """Controller-owned passive phase-transition and anomaly detector."""

    def __init__(
        self,
        controller: Controller,
        *,
        cooldown_ticks: int = 50,
        milestone_cooldown_ticks: int = 50,
        max_milestones_per_run: int = 24,
    ) -> None:
        self.c = controller
        self.cooldown_ticks = int(cooldown_ticks)
        self.milestone_cooldown_ticks = int(milestone_cooldown_ticks)
        self.max_milestones_per_run = int(max_milestones_per_run)
        self._states: dict[str, _RunWatchState] = {}

    def _state_for(self, run_id: str) -> _RunWatchState:
        st = self._states.get(run_id)
        if st is None:
            if len(self._states) >= MAX_TRACKED_RUNS:
                # Evict oldest inactive entry first to guarantee O(1) bounded memory
                evict_key = next(
                    (rid for rid in self._states if rid not in self.c.jobs),
                    next(iter(self._states)),
                )
                self._states.pop(evict_key, None)
            st = _RunWatchState()
            # Restore existing milestone count for resumed runs
            row = self.c.db.one(
                "SELECT COUNT(*) AS cnt FROM checkpoints WHERE run_id=? AND reason='milestone'",
                (run_id,),
            )
            if row is not None:
                st.milestones_triggered = int(row["cnt"])
            self._states[run_id] = st
        return st

    def _row_to_dict(self, r: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": str(r["id"]),
            "run_id": str(r["run_id"]),
            "substrate": str(r["substrate"]),
            "tick": int(r["tick"]),
            "kind": str(r["kind"]),
            "severity": str(r["severity"]),
            "metric": str(r["metric"]),
            "prev_value": float(r["prev_value"]) if r["prev_value"] is not None else None,
            "value": float(r["value"]) if r["value"] is not None else None,
            "detail": json.loads(r["detail_json"]) if r["detail_json"] else {},
            "checkpoint_id": r["checkpoint_id"],
            "suggested_template_id": r["suggested_template_id"],
            "campaign_id": r["campaign_id"],
            "acknowledged": bool(r["acknowledged"]),
            "created_at": float(r["created_at"]),
        }

    def observe_metrics(
        self,
        run_id: str,
        substrate: str,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Passively inspect streamed metric rows and persist/emit any detected alerts."""
        if not rows or self.c._db_closed:
            return []
        st = self._state_for(run_id)
        created: list[dict[str, Any]] = []
        is_civ = substrate == "civilization_world"

        for row in rows:
            tick, vals = _extract_values(row)
            if not vals:
                continue
            candidates: list[dict[str, Any]] = []

            # 1. population_collapse: >= 40% drop from rolling peak when peak >= 20
            if "population" in vals:
                pop = vals["population"]
                if st.rolling_pop:
                    peak = max(st.rolling_pop)
                    if peak >= 20.0 and pop <= 0.60 * peak:
                        candidates.append(
                            {
                                "kind": "population_collapse",
                                "severity": "warn",
                                "metric": "population",
                                "prev_value": peak,
                                "value": pop,
                                "suggested_template_id": "civ_norms_altruism" if is_civ else None,
                                "detail": {
                                    "peak_population": round(peak, 2),
                                    "drop_fraction": round(1.0 - pop / peak, 4),
                                },
                            }
                        )
                st.rolling_pop.append(pop)

            # 2. era_transition: era incremented
            if "era" in vals:
                era = vals["era"]
                prev_era = st.last_values.get("era")
                if prev_era is not None and era > prev_era:
                    candidates.append(
                        {
                            "kind": "era_transition",
                            "severity": "info",
                            "metric": "era",
                            "prev_value": prev_era,
                            "value": era,
                            "suggested_template_id": "civ_roads_corridors" if is_civ else None,
                            "detail": {"from_era": int(prev_era), "to_era": int(era)},
                        }
                    )

            # 3. ruin_rediscovery: cumulative rediscoveries increased
            if "ruin_rediscoveries" in vals:
                redisc = vals["ruin_rediscoveries"]
                prev_redisc = st.last_values.get("ruin_rediscoveries")
                if prev_redisc is not None and redisc > prev_redisc:
                    candidates.append(
                        {
                            "kind": "ruin_rediscovery",
                            "severity": "info",
                            "metric": "ruin_rediscoveries",
                            "prev_value": prev_redisc,
                            "value": redisc,
                            "suggested_template_id": "civ_roads_corridors" if is_civ else None,
                            "detail": {"rediscoveries_delta": int(redisc - prev_redisc)},
                        }
                    )

            # 4. tech_leap: improvement_depth jumps >= 2 above prior max when prior max >= 1
            if "improvement_depth" in vals:
                depth = vals["improvement_depth"]
                if st.max_depth_seen >= 1.0 and depth >= st.max_depth_seen + 2.0:
                    candidates.append(
                        {
                            "kind": "tech_leap",
                            "severity": "info",
                            "metric": "improvement_depth",
                            "prev_value": st.max_depth_seen,
                            "value": depth,
                            "suggested_template_id": "civ_norms_altruism" if is_civ else None,
                            "detail": {"jump": round(depth - st.max_depth_seen, 2)},
                        }
                    )
                if depth > st.max_depth_seen:
                    st.max_depth_seen = depth

            # 5. polity_shift: polity_count changes >= 2 or cultural_polarization jumps >= 0.25
            if st.ticks_seen >= 20:
                polity_triggered = False
                if "polity_count" in vals and "polity_count" in st.last_values:
                    pc = vals["polity_count"]
                    prev_pc = st.last_values["polity_count"]
                    if abs(pc - prev_pc) >= 2.0:
                        polity_triggered = True
                        candidates.append(
                            {
                                "kind": "polity_shift",
                                "severity": "info",
                                "metric": "polity_count",
                                "prev_value": prev_pc,
                                "value": pc,
                                "suggested_template_id": (
                                    "civ_symbols_polarization" if is_civ else None
                                ),
                                "detail": {"delta": round(pc - prev_pc, 2)},
                            }
                        )
                if (
                    not polity_triggered
                    and "cultural_polarization" in vals
                    and "cultural_polarization" in st.last_values
                ):
                    cp = vals["cultural_polarization"]
                    prev_cp = st.last_values["cultural_polarization"]
                    if abs(cp - prev_cp) >= 0.25:
                        candidates.append(
                            {
                                "kind": "polity_shift",
                                "severity": "info",
                                "metric": "cultural_polarization",
                                "prev_value": prev_cp,
                                "value": cp,
                                "suggested_template_id": (
                                    "civ_symbols_polarization" if is_civ else None
                                ),
                                "detail": {"delta": round(cp - prev_cp, 4)},
                            }
                        )

            # 6. metric_anomaly: robust z-score >= 4.0 after warmup >= 25 ticks
            anomaly_emitted = False
            for m_name in ANOMALY_METRICS:
                if m_name not in vals:
                    continue
                cur_v = vals[m_name]
                hist = st.anomaly_history[m_name]
                if not anomaly_emitted and st.ticks_seen >= 25 and len(hist) >= 25:
                    z, med = _robust_z_score(hist, cur_v)
                    if z >= 4.0:
                        anomaly_emitted = True
                        sugg = (
                            "civ_connectome_synchrony"
                            if (m_name == "brain_synchrony" and is_civ)
                            else None
                        )
                        candidates.append(
                            {
                                "kind": "metric_anomaly",
                                "severity": "warn",
                                "metric": m_name,
                                "prev_value": med,
                                "value": cur_v,
                                "suggested_template_id": sugg,
                                "detail": {
                                    "z_score": round(z, 3),
                                    "median": round(med, 4),
                                },
                            }
                        )
                hist.append(cur_v)

            st.last_values.update(vals)
            st.ticks_seen += 1

            # Apply per-(run_id, kind) cooldown, persist alerts, and schedule milestone bookmark
            fired_this_row = False
            for cand in candidates:
                kind = str(cand["kind"])
                last_t = st.last_alert_tick.get(kind)
                if last_t is not None and (tick - last_t) < self.cooldown_ticks:
                    continue
                st.last_alert_tick[kind] = tick
                alert = self._record_alert(run_id, substrate, tick, cand)
                created.append(alert)
                fired_this_row = True

            if fired_this_row:
                self._maybe_trigger_milestone(run_id, tick, st)

        return created

    def _record_alert(
        self,
        run_id: str,
        substrate: str,
        tick: int,
        cand: dict[str, Any],
    ) -> dict[str, Any]:
        aid = "alt_" + secrets.token_hex(8)
        now = time.time()
        self.c.db.execute(
            "INSERT INTO watcher_alerts("
            "id, run_id, substrate, tick, kind, severity, metric, prev_value, value, "
            "detail_json, checkpoint_id, suggested_template_id, campaign_id, acknowledged, "
            "created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                aid,
                run_id,
                substrate,
                int(tick),
                str(cand["kind"]),
                str(cand["severity"]),
                str(cand["metric"]),
                float(cand["prev_value"]) if cand.get("prev_value") is not None else None,
                float(cand["value"]) if cand.get("value") is not None else None,
                canonical_json(cand.get("detail") or {}),
                None,
                cand.get("suggested_template_id"),
                None,
                0,
                now,
            ),
        )
        alert = {
            "id": aid,
            "run_id": run_id,
            "substrate": substrate,
            "tick": int(tick),
            "kind": str(cand["kind"]),
            "severity": str(cand["severity"]),
            "metric": str(cand["metric"]),
            "prev_value": float(cand["prev_value"]) if cand.get("prev_value") is not None else None,
            "value": float(cand["value"]) if cand.get("value") is not None else None,
            "detail": dict(cand.get("detail") or {}),
            "checkpoint_id": None,
            "suggested_template_id": cand.get("suggested_template_id"),
            "campaign_id": None,
            "acknowledged": False,
            "created_at": now,
        }
        self.c._emit_event(
            run_id,
            "watcher_alert",
            {
                "alert_id": aid,
                "kind": alert["kind"],
                "severity": alert["severity"],
                "metric": alert["metric"],
                "prev_value": alert["prev_value"],
                "value": alert["value"],
                "suggested_template_id": alert["suggested_template_id"],
            },
            clock=int(tick),
            severity="warning" if alert["severity"] == "warn" else "info",
        )
        return alert

    def _maybe_trigger_milestone(self, run_id: str, tick: int, st: _RunWatchState) -> bool:
        if st.milestones_triggered >= self.max_milestones_per_run:
            return False
        if (tick - st.last_milestone_tick) < self.milestone_cooldown_ticks:
            return False
        job = self.c.jobs.get(run_id)
        if job is None or job.finished:
            return False
        st.milestones_triggered += 1
        st.last_milestone_tick = tick
        with contextlib.suppress(OSError, BrokenPipeError):
            job.handle.conn.send(
                {
                    "command_id": "watcher_" + secrets.token_hex(6),
                    "kind": "checkpoint",
                    "payload": {"reason": "milestone"},
                }
            )
            return True
        return False

    def on_checkpoint(self, run_id: str, checkpoint_id: str, tick: int, reason: str) -> None:
        """Link a newly published protected milestone checkpoint to recent unlinked alerts."""
        if reason != "milestone" or self.c._db_closed:
            return
        window = max(200, self.milestone_cooldown_ticks * 2)
        self.c.db.execute(
            "UPDATE watcher_alerts SET checkpoint_id=? "
            "WHERE run_id=? AND checkpoint_id IS NULL AND ABS(tick - ?) <= ?",
            (checkpoint_id, run_id, int(tick), int(window)),
        )

    def list_alerts(self, run_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        capped = max(1, min(500, int(limit)))
        if run_id is not None:
            self.c._run_row(run_id)
            rows = self.c.db.all(
                "SELECT * FROM watcher_alerts WHERE run_id=? "
                "ORDER BY tick DESC, created_at DESC LIMIT ?",
                (run_id, capped),
            )
        else:
            rows = self.c.db.all(
                "SELECT * FROM watcher_alerts ORDER BY created_at DESC, tick DESC LIMIT ?",
                (capped,),
            )
        return [self._row_to_dict(dict(r)) for r in rows]

    def _get_alert_row(self, run_id: str, alert_id: str) -> dict[str, Any]:
        from alife_lab.service.controller import NotFound

        row = self.c.db.one(
            "SELECT * FROM watcher_alerts WHERE id=? AND run_id=?",
            (alert_id, run_id),
        )
        if row is None:
            raise NotFound(f"watcher alert {alert_id!r} not found for run {run_id!r}")
        return dict(row)

    def ack_alert(self, run_id: str, alert_id: str) -> dict[str, Any]:
        self._get_alert_row(run_id, alert_id)
        self.c.db.execute(
            "UPDATE watcher_alerts SET acknowledged=1 WHERE id=? AND run_id=?",
            (alert_id, run_id),
        )
        return self._row_to_dict(self._get_alert_row(run_id, alert_id))

    async def investigate_alert(
        self,
        run_id: str,
        alert_id: str,
        *,
        seeds: list[int] | None = None,
        horizon_ticks: int | None = None,
    ) -> dict[str, Any]:
        """Launch a bounded Slice 4 causal verification campaign directly from a watcher alert."""
        from alife_lab.service.controller import ControllerError

        row = self._get_alert_row(run_id, alert_id)
        tpl_id = row["suggested_template_id"]
        if not tpl_id and row["substrate"] == "civilization_world":
            tpl_id = "civ_roads_corridors"
        if not tpl_id:
            raise ControllerError(
                f"no autonomous verification template is available for substrate "
                f"{row['substrate']!r} alert {row['kind']!r}"
            )
        title = f"Watcher verification: {row['kind']} @ tick {row['tick']}"
        campaign = await self.c.research_agent.create_campaign(
            template_id=str(tpl_id),
            title=title,
            seeds=seeds,
            horizon_ticks=horizon_ticks,
        )
        self.c.db.execute(
            "UPDATE watcher_alerts SET campaign_id=?, acknowledged=1 WHERE id=? AND run_id=?",
            (str(campaign["id"]), alert_id, run_id),
        )
        updated = self._row_to_dict(self._get_alert_row(run_id, alert_id))
        return {"alert": updated, "campaign": campaign}
