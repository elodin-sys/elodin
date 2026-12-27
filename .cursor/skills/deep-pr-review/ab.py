#!/usr/bin/env python3
"""A/B one shell snippet on two Elodin checkouts, then compare what it measured.

    ab.py run NAME --dir DIR --base CHECKOUT --head CHECKOUT [--runs N] -- 'SNIPPET'
    ab.py report --dir DIR [NAME ...]

The snippet runs under bash inside each checkout's `nix develop`, from its root, with:

    $OUT    this run's directory: write fps.csv, receipt.json, db/ here
    $SHOT   this run's screenshot path
    $PORT   first of the three ports checked for being free (DB, assets +1, gRPC +2)
    $SIDE   base or head

Runs are ordered base head head base ... so drift hits both sides alike. `report` reads
$OUT/fps.csv (ELODIN_FPS_LOG), $OUT/receipt.json (ELODIN_SIM_SUMMARY_JSON) and the log
(sim `bench`, `elodin-db-bench --json`, cranelift `bench_checkpoint`, and lines such as
`AB_METRIC export_s 1.23 [lower|higher]`). A scenario named NAME-aa with the same checkout
on both sides sets the noise floor for NAME.

DIR/base and DIR/head hold <run>.png/.log/.exit, the layout branch-regression's
compare_runs.py reads. Standard library only; macOS and Linux.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

SIDES = ("base", "head")
RUN_NAME = re.compile(r"(.+)-(\d+)")
BUILD_HASH = re.compile(r"\+([0-9a-f]{7,40})(\.dirty)?")
SHELL_TOOLS = {"bash", "sh", "zsh", "nix", "git", "git-remote-https", "sleep", "uv", "tee"}
MIN_SAMPLES = 3  # shorter-lived processes are caught on one side and missed on the other

# (metric pattern, better direction, relative tolerance, absolute tolerance); first match wins.
RULES = (
    ("fps_worst5s", "higher", 0.15, 2.0),
    ("fps_*", "higher", 0.05, 1.0),
    ("frame_ms_*", "lower", 0.10, 0.3),
    ("work_us_per_cycle", "lower", 0.05, 1.0),
    ("*_p50_us", "lower", 0.05, 1.0),
    ("behind_frac", "lower", 0.0, 0.01),
    ("rtf*", "higher", 0.05, 0.0),
    ("tick_ms_median", "lower", 0.05, 0.0015),
    ("build_ms", "lower", 0.15, 200.0),
    ("compile_s", "lower", 0.15, 0.5),
    ("*achieved_ratio", "higher", 0.02, 0.0),
    ("*writes_per_sec*", "higher", 0.05, 0.0),
    ("*send_p99_us", "lower", 0.25, 50.0),
    ("replay_ns*", "lower", 0.01, 0.0),
    ("stream_filter_updates", "lower", 0.0, 1.0),
    ("rss_peak_mb*", "lower", 0.10, 30.0),
    ("cpu_s*", "lower", 0.10, 1.0),
    ("*", "lower", 0.05, 0.0),
)


# --- run ---------------------------------------------------------------------------------


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def shell(snippet: str) -> list[str]:
    return ["nix", "develop", "--command", "bash", "-c", snippet]


def check_build(side: str, root: Path, env: dict[str, str]) -> list[str]:
    """Problems that would make this checkout measure some other commit's build."""
    probe = (
        "elodin --version; elodin-db --version; "
        "python -c 'import elodin; print(\"sdk\", elodin.__version__, elodin.__file__)'"
    )
    done = subprocess.run(shell(probe), cwd=root, env=env, capture_output=True, text=True)
    sha = git(root, "rev-parse", "HEAD")
    problems = []
    for tool in ("elodin ", "elodin-db ", "sdk "):
        line = next((x for x in done.stdout.splitlines() if x.startswith(tool)), None)
        found = line and BUILD_HASH.search(line)
        if not found:
            problems.append(f"{side}: {tool.strip()} is not installed (run `just install`)")
            continue
        print(f"{side}: {line}")
        if not sha.startswith(found[1]):
            problems.append(
                f"{side}: {tool.strip()} was built from {found[1]}, checkout is {sha[:9]}"
            )
        if found[2]:
            print(f"{side}: note: {tool.strip()} was built from a modified tree")
        if tool == "sdk " and not Path(line.split(None, 2)[2]).resolve().is_relative_to(root):
            problems.append(f"{side}: python imports elodin from outside the checkout: {line}")
    return problems


def listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def cpu_seconds(text: str) -> float:
    """Parse ps TIME: macOS `M:SS.ss`, Linux `[D-]HH:MM:SS`."""
    days, _, clock = text.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + 86400 * int(days or 0)


def processes() -> dict[int, tuple[int, float, float, str]]:
    """pid -> (parent pid, RSS in MB, CPU seconds, command line)."""
    listing = subprocess.run(
        ["ps", "-Ao", "pid=,ppid=,rss=,time=,command="], capture_output=True, text=True
    ).stdout
    table = {}
    for line in listing.splitlines():
        fields = line.split(None, 4)
        if len(fields) == 5:
            pid, ppid, rss, cpu, command = fields
            if command.startswith("(") or "<defunct>" in command:
                continue
            table[int(pid)] = (int(ppid), int(rss) / 1024, cpu_seconds(cpu), command)
    return table


def label(command: str) -> str:
    argv = command.split()
    name = os.path.basename(argv[0])
    if name.startswith("python"):
        return "python"
    if name == "elodin" and len(argv) > 1 and argv[1].replace("-", "").isalpha():
        return f"elodin {argv[1]}"
    return name


class Tree:
    """Every process a run started, including ones that changed process group."""

    def __init__(self, root_pid: int) -> None:
        self.root_pid = root_pid
        self.commands: dict[int, str] = {}
        self.cpu: dict[int, float] = {}
        self.rss_peak: dict[str, float] = {}
        self.samples: dict[str, int] = {}

    def alive(self, table: dict) -> set[int]:
        # Matching the command too keeps a recycled pid from being mistaken for ours.
        return {pid for pid, cmd in self.commands.items() if pid in table and table[pid][3] == cmd}

    def sample(self) -> dict[str, tuple[float, float]]:
        table = processes()
        members = self.alive(table) | ({self.root_pid} & table.keys())
        grew = True
        while grew:
            children = {pid for pid, row in table.items() if row[0] in members} - members
            members |= children
            grew = bool(children)
        totals: dict[str, tuple[float, float]] = {}
        for pid in members:
            _, rss, cpu, command = table[pid]
            self.commands[pid] = command
            name = label(command)
            if name in SHELL_TOOLS:
                continue
            self.cpu[pid] = max(cpu, self.cpu.get(pid, 0.0))
            seen = totals.get(name, (0.0, 0.0))
            totals[name] = (seen[0] + rss, seen[1] + cpu)
        for name, (rss, _) in totals.items():
            self.rss_peak[name] = max(rss, self.rss_peak.get(name, 0.0))
            self.samples[name] = self.samples.get(name, 0) + 1
        return totals

    def usage(self) -> dict[str, dict[str, float]]:
        cpu: dict[str, float] = {}
        for pid, seconds in self.cpu.items():
            name = label(self.commands[pid])
            cpu[name] = cpu.get(name, 0.0) + seconds
        lasting = [name for name, count in self.samples.items() if count >= MIN_SAMPLES]
        return {
            "rss_peak_mb": {name: self.rss_peak[name] for name in lasting},
            "cpu_s": {name: cpu.get(name, 0.0) for name in lasting},
        }

    def stop(self, grace: float = 15.0) -> None:
        """TERM first so simulations can write their receipts, then KILL what is left."""
        self.sample()
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
            for pid in self.alive(processes()):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + wait
            while self.alive(processes()) and time.monotonic() < deadline:
                time.sleep(0.25)


def scrub(log: Path, root: Path, out: Path) -> None:
    """Drop side-specific paths so the two logs diff cleanly."""
    text = log.read_text(errors="replace")
    for path, name in ((out, "<out>"), (root, "<repo>")):
        full = str(path)
        for form in (full, full.removeprefix("/private")):
            text = text.replace(form, name)
    log.write_text(text)


def run_once(args: argparse.Namespace, side: str, root: Path, env: dict, name: str) -> int:
    capture = args.dir / side
    out = capture / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    log, shot = capture / f"{name}.log", capture / f"{name}.png"
    shot.unlink(missing_ok=True)
    env = env | {"OUT": str(out), "SHOT": str(shot), "PORT": str(args.port), "SIDE": side}

    started, load = time.monotonic(), os.getloadavg()[0]
    with log.open("wb") as sink, (out / "ps.csv").open("w", newline="") as samples:
        proc = subprocess.Popen(
            shell(args.snippet),
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        tree, table = Tree(proc.pid), csv.writer(samples)
        table.writerow(("elapsed_s", "process", "rss_mb", "cpu_s"))
        ended = "exit"
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                if args.duration and elapsed >= args.duration:
                    ended = "duration"
                    break
                if elapsed >= args.timeout:
                    ended = "timeout"
                    break
                for process, (rss, cpu) in tree.sample().items():
                    table.writerow((f"{elapsed:.1f}", process, f"{rss:.0f}", f"{cpu:.2f}"))
                time.sleep(1.0)
            wall = time.monotonic() - started
        finally:
            tree.stop()
            proc.wait()
    status = {"exit": proc.returncode, "duration": 0, "timeout": 124}[ended]
    scrub(log, root, out)
    (capture / f"{name}.exit").write_text(f"{status}\n")
    record = {
        "ended": ended,
        "exit": status,
        "wall_s": round(wall, 1),
        "load1_before": round(load, 1),
        "snippet": args.snippet,
    } | tree.usage()
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    if not args.keep_db:
        for db in out.glob("db*"):
            shutil.rmtree(db, ignore_errors=True)
    print(f"  {side:4} {name}: {ended}, status {status}, {wall:.0f} s", flush=True)
    return status


def cmd_run(args: argparse.Namespace) -> int:
    roots = {"base": args.base.resolve(), "head": args.head.resolve()}
    args.dir = args.dir.resolve()
    env = os.environ | {"ELODIN_SHELL_ID": args.shell_id}
    if RUN_NAME.fullmatch(args.name):
        sys.exit(f"scenario name must not end in -<number>: {args.name}")

    problems = []
    for side in SIDES:
        if side == "base" or roots["head"] != roots["base"]:
            problems += check_build(side, roots[side], env)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        if not args.unchecked:
            sys.exit("not measuring: the builds do not match the checkouts")

    ports = range(args.port, args.port + 3)
    busy = [port for port in ports if listening(port)]
    if busy:
        sys.exit(f"ports {busy} are in use; stop that process yourself, or pass --port")
    cores = os.cpu_count() or 1
    if os.getloadavg()[0] > cores / 2:
        print(f"warning: load average {os.getloadavg()[0]:.1f} on {cores} cores; expect noise")

    for side in SIDES:
        (args.dir / side).mkdir(parents=True, exist_ok=True)
        commit = git(roots[side], "rev-parse", "HEAD")
        branch = git(roots[side], "branch", "--show-current")
        (args.dir / side / "commit.txt").write_text(f"{commit}\n{branch}\n")

    failed = False
    for index in range(1, args.runs + 1):
        for side in SIDES if index % 2 else reversed(SIDES):
            failed |= run_once(args, side, roots[side], env, f"{args.name}-{index}") != 0
            deadline = time.monotonic() + 20
            while any(listening(port) for port in ports):
                if time.monotonic() > deadline:
                    sys.exit(f"a port in {args.port}-{args.port + 2} is still in use after a run")
                time.sleep(0.5)
            time.sleep(args.cooldown)
    return int(failed)


# --- report ------------------------------------------------------------------------------


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def fps_metrics(path: Path, warmup: float) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open() as handle:
        rows = [row for row in csv.DictReader(handle) if float(row["elapsed_s"]) >= warmup]
    if len(rows) < 5:
        return {}
    fps = [float(row["fps"]) for row in rows]
    frame = sorted(float(row["frame_time_ms"]) for row in rows)
    return {
        "fps_median": statistics.median(fps),
        # A collapse late in the run barely moves the median.
        "fps_tail": statistics.median(fps[-max(5, len(fps) // 4) :]),
        "fps_worst5s": min(statistics.fmean(fps[i : i + 5]) for i in range(len(fps) - 4)),
        "frame_ms_p95": frame[min(len(frame) - 1, int(0.95 * len(frame)))],
    }


def receipt_metrics(receipt: dict) -> dict[str, float]:
    cycles = receipt.get("cycles")
    if not cycles:
        return {}
    pacing = receipt["real_time_pacing"]["sum_ns"]
    metrics = {
        "work_us_per_cycle": (receipt["total_cycle"]["sum_ns"] - pacing) / cycles / 1e3,
        "behind_frac": receipt["pacing_behind_events"] / cycles,
    }
    for phase in ("world_run", "commit", "copy_db_to_world", "callback"):
        if receipt[phase]["count"]:
            metrics[f"{phase}_p50_us"] = receipt[phase]["p50_ns"] / 1e3
    if receipt["simulation_rate_hz"]:
        # Not wall_ns: that keeps counting while a finished sim serves its database.
        simulated = receipt["steps"] / receipt["simulation_rate_hz"]
        metrics["rtf"] = simulated / (receipt["total_cycle"]["sum_ns"] / 1e9)
    if receipt.get("entry_unix_ns") and receipt.get("compile_done_unix_ns"):
        metrics["compile_s"] = (receipt["compile_done_unix_ns"] - receipt["entry_unix_ns"]) / 1e9
    return metrics


def log_metrics(text: str) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """Metrics, values that must be identical on both sides, and explicit directions."""
    metrics: dict[str, float] = {}
    exact: dict[str, str] = {}
    better: dict[str, str] = {}
    for name, pattern in (
        ("tick_ms_median", r"^= tick time:.*\(median ([\d.]+) ms"),
        ("build_ms", r"^build time:\s+([\d.]+) ms"),
        ("rtf_bench", r"^real_time_factor_median:\s+([\d.]+)"),
    ):
        if found := re.findall(pattern, text, re.MULTILINE):
            metrics[name] = float(found[-1])
    for line in text.splitlines():
        if line.startswith('{"scenario"'):
            row = json.loads(line)
            key = f"db[{row['scenario']} {row['mode']}]"
            metrics[f"{key}.achieved_ratio"] = row["achieved_ratio"]
            metrics[f"{key}.writes_per_sec"] = row["throughput_writes_per_sec"]
            metrics[f"{key}.send_p99_us"] = row["send_latency_p99_us"]
            if row["per_second_throughput"]:
                metrics[f"{key}.writes_per_sec_worst"] = min(row["per_second_throughput"])
        elif line.startswith("BENCH {"):
            row = json.loads(line[6:])
            metrics[f"replay_ns[thrash {row['thrash_mb']} MB]"] = row["median_ns"]
            exact["output hash"] = row["hash"]
            exact["first tick mismatches"] = str(row["first_tick_mismatches"])
        elif line.startswith("AB_METRIC "):
            _, name, value, *direction = line.split()
            metrics[name] = float(value)
            if direction:
                better[name] = direction[0]
    if "live stream filter updated" in text:
        metrics["stream_filter_updates"] = text.count("live stream filter updated")
    return metrics, exact, better


def load_run(capture: Path, name: str, warmup: float) -> dict:
    out, log = capture / name, capture / f"{name}.log"
    metrics, exact, better = log_metrics(log.read_text(errors="replace") if log.exists() else "")
    metrics |= fps_metrics(out / "fps.csv", warmup)
    metrics |= receipt_metrics(read_json(out / "receipt.json"))
    record = read_json(out / "run.json")
    uncapped = "novsync" in record.get("snippet", "")
    for key in ("rss_peak_mb", "cpu_s"):
        for process, value in record.get(key, {}).items():
            # Without vsync a faster editor draws more frames, so its CPU time says nothing.
            if not (key == "cpu_s" and uncapped and process == "elodin editor"):
                metrics[f"{key}[{process}]"] = value
    return {
        "metrics": metrics,
        "exact": exact,
        "better": better,
        "exit": (capture / f"{name}.exit").read_text().strip(),
    }


def rule(metric: str, explicit: dict[str, str]) -> tuple[str, float, float]:
    direction, rel, absolute = next(r[1:] for r in RULES if fnmatch(metric, r[0]))
    return explicit.get(metric, direction), rel, absolute


def half_range(values: list[float], scale: float) -> float:
    return (max(values) - min(values)) / 2 / scale


def judge(base: list[float], head: list[float], rules: tuple, floor: float) -> tuple[float, str]:
    """Noise as a fraction of base, and the verdict on head."""
    better, rel, absolute = rules
    middle = statistics.median(base)
    scale = abs(middle) or 1.0
    sign = 1 if better == "lower" else -1
    worse = sign * (statistics.median(head) - middle)
    noise = max(half_range(base, scale), half_range(head, scale), floor)
    if abs(worse) <= max(rel * scale, absolute):
        return noise, "ok"
    pairs = [sign * (h - b) * (1 if worse > 0 else -1) > 0 for b, h in zip(base, head)]
    agree = sum(pairs) >= len(pairs) - (len(pairs) >= 5)
    if len(pairs) < 3 or abs(worse) / scale <= noise or not agree:
        return noise, "unclear"
    return noise, "WORSE" if worse > 0 else "better"


def scenarios(directory: Path, warmup: float) -> dict[str, dict[str, list[dict]]]:
    found: dict[str, dict[str, list[dict]]] = {}
    for side in SIDES:
        exits = [(RUN_NAME.fullmatch(p.stem), p) for p in (directory / side).glob("*.exit")]
        for match, path in sorted((int(m[2]), p) for m, p in exits if m):
            name = RUN_NAME.fullmatch(path.stem)[1]
            runs = found.setdefault(name, {s: [] for s in SIDES})
            runs[side].append(load_run(path.parent, path.stem, warmup))
    return found


def series(runs: list[dict], metric: str) -> list[float]:
    return [run["metrics"][metric] for run in runs if metric in run["metrics"]]


def noise_floor(control: dict[str, list[dict]] | None, metric: str) -> float:
    if not control:
        return 0.0
    first, second = (series(control[side], metric) for side in SIDES)
    if not first or not second:
        return 0.0
    middle = statistics.median(first)
    scale = abs(middle) or 1.0
    shift = abs(statistics.median(second) - middle) / scale
    return max(shift, half_range(first, scale), half_range(second, scale))


def number(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def cmd_report(args: argparse.Namespace) -> int:
    found = scenarios(args.dir, args.warmup)
    names = args.names or sorted(found)
    if not names or any(name not in found for name in names):
        print(f"no runs for {names or 'any scenario'} under {args.dir}", file=sys.stderr)
        return 2
    commits = [(args.dir / side / "commit.txt").read_text().split()[0][:9] for side in SIDES]
    print(f"base `{commits[0]}`, head `{commits[1]}`")
    flagged = []
    for name in names:
        base, head = found[name]["base"], found[name]["head"]
        control = found.get(f"{name}-aa")
        print(f"\n### {name} ({len(base)} base, {len(head)} head runs)\n")
        problems, regressed = [], False
        exits = [" ".join(run["exit"] for run in side) for side in (base, head)]
        if any(run["exit"] != "0" for run in base + head):
            problems.append(f"exit status: base {exits[0]}, head {exits[1]}")
        for key in sorted({k for run in base + head for k in run["exact"]}):
            values = [{run["exact"].get(key) for run in side} for side in (base, head)]
            if values[0] != values[1]:
                problems.append(f"{key} differs: base {values[0]}, head {values[1]}")
        explicit = {k: v for run in base + head for k, v in run["better"].items()}
        metrics = sorted({m for run in base + head for m in run["metrics"]})
        if metrics:
            print("| metric | base | head | change | noise | verdict |")
            print("|---|---:|---:|---:|---:|---|")
        for metric in metrics:
            b, h = series(base, metric), series(head, metric)
            if not b or not h:
                problems.append(f"{metric} was only measured on {'base' if b else 'head'}")
                continue
            noise, verdict = judge(b, h, rule(metric, explicit), noise_floor(control, metric))
            before, after = statistics.median(b), statistics.median(h)
            change = f"{(after - before) / abs(before):+.1%}" if before else "n/a"
            print(
                f"| {metric} | {number(before)} | {number(after)} | {change} "
                f"| ±{noise:.1%} | {verdict} |"
            )
            regressed |= verdict == "WORSE"
        if not metrics:
            problems.append("no metrics found")
        if problems:
            print("\n" + "\n".join(f"- **{problem}**" for problem in problems))
        if problems or regressed:
            flagged.append(name)
    if flagged:
        print(f"\nFlagged: {', '.join(flagged)}")
    return int(bool(flagged))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a snippet on both checkouts")
    run.add_argument("name")
    run.add_argument("--dir", type=Path, required=True)
    run.add_argument("--base", type=Path, required=True)
    run.add_argument("--head", type=Path, required=True)
    run.add_argument("--runs", type=int, default=3, help="runs per side (default 3)")
    run.add_argument("--cooldown", type=float, default=20, help="seconds between runs")
    run.add_argument("--timeout", type=float, default=600, help="seconds; recorded as status 124")
    run.add_argument("--duration", type=float, help="stop after this long and count it as success")
    run.add_argument("--port", type=int, default=2240)
    run.add_argument("--shell-id", default="deep-pr-review", help="ELODIN_SHELL_ID")
    run.add_argument("--keep-db", action="store_true", help="keep $OUT/db* after each run")
    run.add_argument("--unchecked", action="store_true", help="measure even if a build is stale")
    run.add_argument("snippet")
    run.set_defaults(handler=cmd_run)

    report = commands.add_parser("report", help="compare the recorded runs")
    report.add_argument("names", nargs="*")
    report.add_argument("--dir", type=Path, required=True)
    report.add_argument("--warmup", type=float, default=10, help="seconds of fps.csv to skip")
    report.set_defaults(handler=cmd_report)

    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
