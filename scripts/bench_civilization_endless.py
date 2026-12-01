"""CPU-only long-horizon endurance & resource-flatness benchmark for ``civilization_world``.

Measures early/mid/late throughput, RSS memory, tracemalloc heap flatness, bounded
SkillRegistry and World Chronicle sizes, serialized checkpoint byte flatness, exact mass
conservation residual, and bit-exact checkpoint restore across thousands of ticks.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import psutil

from alife_lab.artifacts.store import decode_checkpoint, encode_checkpoint
from alife_lab.service.catalog import load_presets
from alife_lab.substrates import get_adapter

DEFAULT_PRESETS = (
    "civilization_world_endless",
    "civilization_world_connectome_worm",
    "civilization_world_polities",
)


def benchmark_preset(
    preset_id: str,
    ticks: int,
    sample_every: int,
    configs_dir: Path,
) -> dict[str, Any]:
    presets = load_presets(configs_dir)
    if preset_id not in presets:
        raise SystemExit(f"unknown preset {preset_id!r}")
    spec = presets[preset_id].spec
    ad = get_adapter("civilization_world")
    proc = psutil.Process()

    gc.collect()
    state = ad.initialize(spec)
    samples: list[dict[str, Any]] = []
    max_residual = 0.0
    max_registry = 0
    max_chronicle = 0

    seg_start = time.perf_counter()
    seg_tick_start = 0
    t_all_start = seg_start

    for step_idx in range(1, ticks + 1):
        state = ad.step(state, spec)
        if step_idx % sample_every == 0 or step_idx == ticks:
            now = time.perf_counter()
            seg_ticks = step_idx - seg_tick_start
            tps = seg_ticks / max(1e-9, now - seg_start)
            m = ad.metrics(state, spec)
            res = float(m.get("resource_ledger_residual") or 0.0)
            max_residual = max(max_residual, res)
            reg_n = len(state.registry.procedures)
            chr_n = len(state.chronicle)
            max_registry = max(max_registry, reg_n)
            max_chronicle = max(max_chronicle, chr_n)

            ser = ad.serialize_state(state)
            ckpt_bytes = encode_checkpoint(ser["arrays"], ser["meta"])
            ckpt_kb = len(ckpt_bytes) / 1024.0
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

            samples.append(
                {
                    "tick": step_idx,
                    "ticks_per_sec": round(tps, 2),
                    "population": int(m.get("population") or 0),
                    "era": int(m.get("era") or 1),
                    "structures": int(m.get("active_structures") or 0),
                    "ruins": int(m.get("active_ruins") or 0),
                    "ruin_rediscoveries": int(m.get("ruin_rediscoveries") or 0),
                    "registry_size": reg_n,
                    "chronicle_size": chr_n,
                    "checkpoint_kb": round(ckpt_kb, 2),
                    "rss_mb": round(rss_mb, 2),
                    "residual": res,
                }
            )
            seg_start = time.perf_counter()
            seg_tick_start = step_idx

    total_elapsed = time.perf_counter() - t_all_start

    # Verify bit-exact checkpoint round-trip + 20-tick deterministic continuation at end
    ser_end = ad.serialize_state(state)
    raw_ckpt = encode_checkpoint(ser_end["arrays"], ser_end["meta"])
    restored = ad.deserialize_state(decode_checkpoint(raw_ckpt), spec)
    exact_immediate = bool(ad.state_distance(state, restored)["exact_equal"])
    final_metrics = ad.metrics(state, spec)
    st_a = state
    st_b = restored
    for _ in range(20):
        st_a = ad.step(st_a, spec)
        st_b = ad.step(st_b, spec)
    exact_after_20 = bool(ad.state_distance(st_a, st_b)["exact_equal"])

    # Measure Python heap flatness with tracemalloc on a post-horizon 100-tick steady-state probe
    # (kept outside the main timing loop so throughput reflects un-instrumented CPU speed).
    gc.collect()
    tracemalloc.start()
    try:
        probe_state = st_a
        for _ in range(100):
            probe_state = ad.step(probe_state, spec)
        tm_cur, tm_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    samples[-1]["tracemalloc_cur_mb"] = round(tm_cur / (1024.0 * 1024.0), 3)
    samples[-1]["tracemalloc_peak_mb"] = round(tm_peak / (1024.0 * 1024.0), 3)

    early = samples[0]
    mid = samples[len(samples) // 2]
    late = samples[-1]
    ckpt_ratio = round(late["checkpoint_kb"] / max(1e-6, early["checkpoint_kb"]), 3)

    return {
        "preset_id": preset_id,
        "ticks": ticks,
        "total_seconds": round(total_elapsed, 2),
        "overall_ticks_per_sec": round(ticks / max(1e-9, total_elapsed), 2),
        "early": early,
        "mid": mid,
        "late": late,
        "checkpoint_kb_ratio_late_over_early": ckpt_ratio,
        "max_registry_size": max_registry,
        "max_chronicle_size": max_chronicle,
        "max_residual": max_residual,
        "final_residual": float(final_metrics.get("resource_ledger_residual") or 0.0),
        "restore_exact_immediate": exact_immediate,
        "restore_exact_after_20_ticks": exact_after_20,
        "final_summary": {
            "population": int(final_metrics.get("population") or 0),
            "era": int(final_metrics.get("era") or 1),
            "births": int(final_metrics.get("births") or 0),
            "deaths": int(final_metrics.get("deaths") or 0),
            "active_structures": int(final_metrics.get("active_structures") or 0),
            "active_ruins": int(final_metrics.get("active_ruins") or 0),
            "ruin_rediscoveries": int(final_metrics.get("ruin_rediscoveries") or 0),
            "trade_count": int(final_metrics.get("trade_count") or 0),
            "polity_count": int(final_metrics.get("polity_count") or 0),
            "altruistic_transfers": int(final_metrics.get("altruistic_transfers") or 0),
            "sanction_events": int(final_metrics.get("sanction_events") or 0),
        },
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Long-horizon scaling and resource-flatness benchmark for civilization_world."
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=20_000,
        help="Total ticks per preset (default: 20000).",
    )
    parser.add_argument(
        "--preset",
        action="append",
        default=None,
        help="Preset ID to benchmark (repeatable; default runs all 3 key presets).",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=1000,
        help="Sampling interval in ticks (default: 1000).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON summary.",
    )
    args = parser.parse_args()

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    preset_ids = tuple(args.preset) if args.preset else DEFAULT_PRESETS
    results: list[dict[str, Any]] = []
    for pid in preset_ids:
        res = benchmark_preset(pid, int(args.ticks), int(args.sample_every), configs_dir)
        results.append(res)
        if not args.as_json:
            print(
                f"[{pid}] ticks={res['ticks']} elapsed={res['total_seconds']}s "
                f"overall={res['overall_ticks_per_sec']} t/s "
                f"(early={res['early']['ticks_per_sec']}, "
                f"mid={res['mid']['ticks_per_sec']}, "
                f"late={res['late']['ticks_per_sec']})"
            )
            print(
                f"  RSS MB: early={res['early']['rss_mb']} mid={res['mid']['rss_mb']} "
                f"late={res['late']['rss_mb']} | "
                f"tracemalloc cur/peak MB: {res['late']['tracemalloc_cur_mb']}/"
                f"{res['late']['tracemalloc_peak_mb']}"
            )
            print(
                f"  ckpt KB: early={res['early']['checkpoint_kb']} "
                f"mid={res['mid']['checkpoint_kb']} late={res['late']['checkpoint_kb']} "
                f"(ratio={res['checkpoint_kb_ratio_late_over_early']}x) | "
                f"max_reg={res['max_registry_size']} max_chron={res['max_chronicle_size']}"
            )
            print(
                f"  max_residual={res['max_residual']:.3e} | "
                f"restore_exact={res['restore_exact_immediate']}/"
                f"{res['restore_exact_after_20_ticks']} | "
                f"final={res['final_summary']}"
            )
    if args.as_json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
