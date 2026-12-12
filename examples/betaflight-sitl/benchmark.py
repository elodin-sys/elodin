#!/usr/bin/env python3
"""Before-and-after 8 kHz lockstep benchmark for betaflight-sitl bridge styles.

Compares `post-step`, `pre-commit-python`, and `pre-commit-native` at 8,000 Hz
under identical idle, CPU/memory-contended, and unpaced CI loads, recording
Elodin run receipts and optional deterministic witness verification.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent
HOOK_BUILD = EXAMPLE / "hook/build.py"
PHASES = (
    "copy_db_to_world",
    "world_run",
    "pre_commit",
    "commit",
    "post_step",
    "callback",
    "total_cycle",
)


def _memory_cpu_aggressor(stop_event: multiprocessing.Event, mb: int = 64) -> None:
    """Apply sustained CPU and memory-bandwidth pressure on background cores."""
    buf = bytearray(mb * 1024 * 1024)
    n = len(buf)
    step = 4096
    i = 0
    while not stop_event.is_set():
        end = min(i + step * 256, n)
        for pos in range(i, end, step):
            buf[pos] = (buf[pos] + 1) & 0xFF
        i = 0 if end >= n else end


def _phase_metrics(summary: dict) -> dict[str, float | int]:
    cycles = int(summary["cycles"])
    wall_ns = max(int(summary["wall_ns"]), 1)
    out: dict[str, float | int] = {
        "cycles": cycles,
        "wall_s": wall_ns / 1e9,
        "effective_hz": cycles * 1e9 / wall_ns,
        "realtime_x": (cycles / 8000.0) / (wall_ns / 1e9),
        "behind_cycles": int(summary["pacing_behind_events"]),
        "late_pct": 100.0 * int(summary["pacing_behind_events"]) / max(cycles, 1),
        "drift_resets": int(summary["pacing_resets"]),
        "commits": (summary.get("sync") or {}).get("commits"),
        "rows_pulled": (summary.get("sync") or {}).get("rows_pulled", 0),
        "bytes_pulled": (summary.get("sync") or {}).get("bytes_pulled", 0),
    }
    for phase in PHASES:
        stats = summary.get(phase) or {}
        cnt = int(stats.get("count", 0))
        out[f"{phase}_mean_us"] = stats.get("sum_ns", 0) / max(cnt, 1) / 1000.0 if cnt else 0.0
        out[f"{phase}_p50_us"] = stats.get("p50_ns", 0) / 1000.0 if cnt else 0.0
        out[f"{phase}_p95_us"] = stats.get("p95_ns", 0) / 1000.0 if cnt else 0.0
        out[f"{phase}_p99_us"] = stats.get("p99_ns", 0) / 1000.0 if cnt else 0.0
        out[f"{phase}_max_us"] = stats.get("max_ns", 0) / 1000.0 if cnt else 0.0
    return out


def run_one(
    *,
    bridge: str,
    sim_time_s: float,
    warmup_ticks: int,
    realtime: bool,
    load_workers: int,
    out_dir: Path,
    python_bin: str,
    witness: bool = False,
    witness_raw: bool = False,
) -> dict:
    subprocess.run(["pkill", "-f", "betaflight_SITL"], capture_output=True, check=False)
    time.sleep(0.25)

    tag = f"{bridge}_{'rt' if realtime else 'afap'}_load{load_workers}"
    case_dir = out_dir / tag
    shutil.rmtree(case_dir, ignore_errors=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    summary_path = case_dir / "summary.json"
    log_path = case_dir / "run.log"
    witness_path = case_dir / "run.witness"

    env = os.environ.copy()
    env.update(
        {
            "ELODIN_BF_BRIDGE": bridge,
            "ELODIN_BF_SIM_TIME_S": f"{sim_time_s:.6g}",
            "ELODIN_BF_REALTIME": "1" if realtime else "0",
            "ELODIN_BF_DB_PATH": str(case_dir / "db"),
            "ELODIN_SIM_WARMUP_TICKS": str(warmup_ticks),
            "ELODIN_SIM_SUMMARY_JSON": str(summary_path),
        }
    )
    if witness and bridge != "post-step":
        env["ELODIN_BF_WITNESS_PATH"] = str(witness_path)
        env["ELODIN_BF_WITNESS_RAW"] = "1" if witness_raw else "0"
        env["ELODIN_BF_START_TIMESTAMP"] = "0"

    stop_ev = multiprocessing.Event()
    procs: list[multiprocessing.Process] = []
    for _ in range(load_workers):
        p = multiprocessing.Process(target=_memory_cpu_aggressor, args=(stop_ev, 64), daemon=True)
        p.start()
        procs.append(p)
    if procs:
        time.sleep(0.3)

    try:
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                [python_bin, str(EXAMPLE / "main.py"), "run"],
                cwd=EXAMPLE,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(45.0, sim_time_s * 4.0 + 25.0),
                check=False,
            )
    finally:
        stop_ev.set()
        for p in procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        subprocess.run(["pkill", "-f", "betaflight_SITL"], capture_output=True, check=False)

    if not summary_path.is_file():
        raise RuntimeError(f"missing receipt for {tag} (rc={proc.returncode}); see {log_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Clean large DB files after extracting receipt.
    shutil.rmtree(case_dir / "db", ignore_errors=True)
    record = {
        "tag": tag,
        "bridge": bridge,
        "realtime": realtime,
        "load_workers": load_workers,
        "returncode": proc.returncode,
        "metrics": _phase_metrics(summary),
        "witness": summary.get("witness"),
    }
    (case_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bridges",
        default="post-step,pre-commit-python,pre-commit-native",
        help="Comma-separated bridge modes to benchmark",
    )
    parser.add_argument("--sim-time", type=float, default=10.0)
    parser.add_argument("--warmup-ticks", type=int, default=2000)
    parser.add_argument("--load-workers", type=int, default=4)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--output", type=Path, default=Path("profile_output/betaflight-sitl"))
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-loaded", action="store_true")
    parser.add_argument("--skip-unpaced", action="store_true")
    args = parser.parse_args()

    bridges = [b.strip() for b in args.bridges.split(",") if b.strip()]
    if not args.skip_build and "pre-commit-native" in bridges:
        subprocess.run([sys.executable, str(HOOK_BUILD)], check=True)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []

    scenarios: list[tuple[str, bool, int]] = [("idle_realtime", True, 0)]
    if not args.skip_loaded:
        scenarios.append(("loaded_realtime", True, args.load_workers))
    if not args.skip_unpaced:
        scenarios.append(("unpaced_afap", False, 0))

    for label, rt, load_w in scenarios:
        print(
            f"\n--- Scenario: {label} (sim_time={args.sim_time}s, load_workers={load_w}) ---",
            flush=True,
        )
        for bridge in bridges:
            rec = run_one(
                bridge=bridge,
                sim_time_s=args.sim_time,
                warmup_ticks=args.warmup_ticks,
                realtime=rt,
                load_workers=load_w,
                out_dir=out_dir,
                python_bin=args.python,
            )
            m = rec["metrics"]
            print(
                f"  {bridge:18s} | {m['commits']:12s} | pulled={m['rows_pulled']:6d} | "
                f"{m['effective_hz']:8.1f} Hz ({m['realtime_x']:4.2f}x) | "
                f"cb mean/p50/p95/p99/max = {m['callback_mean_us']:5.1f}/{m['callback_p50_us']:5.1f}/"
                f"{m['callback_p95_us']:5.1f}/{m['callback_p99_us']:5.1f}/{m['callback_max_us']:5.1f} us | "
                f"late={m['late_pct']:5.2f}% resets={m['drift_resets']}",
                flush=True,
            )
            runs.append({"scenario": label, **rec})

    report = {
        "host": {
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "sim_time_s": args.sim_time,
        "warmup_ticks": args.warmup_ticks,
        "runs": runs,
    }
    (out_dir / "benchmark_matrix.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved benchmark report to {out_dir / 'benchmark_matrix.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
