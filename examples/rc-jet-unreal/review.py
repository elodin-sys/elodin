# /// script
# requires-python = ">=3.10"
# dependencies = ["Pillow>=10"]
# ///
"""Review one packaged flyby. Run with uv run examples/rc-jet-unreal/review.py.

Use --fps 30 and --fps 60 in separate runs for a frame-rate comparison.
The default checks streamed Cesium terrain. Add --usgs to stream imagery on --fixture.
"""

import argparse
import itertools
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageStat

SHOTS = ("level", "bank", "sun", "descent", "gameplay")
AERO_SHOTS = ("fbwa", "horizon", "acro", "manual", "aircraft", "fpv")
CHILDREN = ("arduplane", "rc-jet-controller")
NUMBER = r"(-?\d+(?:\.\d+)?)"
FIELD = re.compile(
    rf"Field {NUMBER} {NUMBER} \| ECEF roundtrip {NUMBER} m \| height {NUMBER} m \| heading {NUMBER}"
)
GROUND = re.compile(rf"Mojave ellipsoid height {NUMBER} m, visual offset {NUMBER} m")
METRIC = re.compile(
    rf"\b(tick|fps|realtime|tiles|bank|height|late_pct|input_to_frame_ms|mode|requested|pending|view|valid|fov|camera_roll)={NUMBER}\b"
)


def observations(text, out):
    # Preserve only named events and numbers. Cesium diagnostics can contain
    # credentials in URLs, authorization headers or even arbitrary response text.
    events = []
    for line in text.splitlines():
        if match := FIELD.search(line):
            keys = ("lat", "lon", "roundtrip_m", "height", "heading")
            events.append({"event": "field", **dict(zip(keys, map(float, match.groups())))})
        elif match := GROUND.search(line):
            height, offset = map(float, match.groups())
            events.append({"event": "terrain", "ellipsoid_m": height, "offset_m": offset})
        elif match := re.search(r"RCJET (restart|fixture|tick|capture)\b(?: (\w+))?", line):
            event = {"event": match[1]}
            if match[1] == "fixture":
                event["usgs"] = "USGS=1" in line
            if match[2] in SHOTS + AERO_SHOTS:
                event["shot"] = match[2]
            event.update({key: float(value) for key, value in METRIC.findall(line)})
            events.append(event)
        elif match := re.search(r"ArduPlane armed in FBWA, controller ready at tick (\d+)", line):
            events.append({"event": "armed", "tick": int(match[1])})
        elif "Fatal error:" in line or "Assertion failed:" in line:
            events.append({"event": "fatal"})
        elif "LogCesium" in line and "Error:" in line:
            events.append({"event": "cesium_error"})
        elif "Error:" in line:
            events.append({"event": "engine_error"})
    (out / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return events


def flight_processes(session):
    # The packaged executable and SITL pair share the process group/session created by Popen.
    found = {}
    if sys.platform == "linux":
        pids = subprocess.run(
            ["ps", "--sid", str(session), "-o", "pid="], capture_output=True, text=True, check=False
        ).stdout.split()
        for pid in pids:
            try:
                name = Path(os.readlink(f"/proc/{pid}/exe")).name
            except OSError:
                continue  # Already exited.
            if name in CHILDREN:
                found[name] = int(pid)
    else:
        out = subprocess.run(
            ["ps", "-axo", "pid=,pgid=,comm="], capture_output=True, text=True, check=False
        ).stdout
        for line in out.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and int(parts[1]) == session:
                name = Path(parts[2].strip()).name
                if name in CHILDREN:
                    found[name] = int(parts[0])
    return found


def run(cmd, timeout, out, cache):
    started = time.monotonic()
    deadline = started + timeout
    seen = {name: set() for name in CHILDREN}
    gpu = []
    smi = shutil.which("nvidia-smi")
    timed_out = False
    # Keep signed requests out of the package and never persist raw Unreal logs.
    with tempfile.TemporaryDirectory() as tmp:
        cold = any("HttpDelayTime=" in value for value in cmd)
        user_dir = Path(tmp) / "cold" if cold else cache / "unreal-user"
        user_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [*cmd, "-NoDefaultLog", f"-UserDir={user_dir}"],
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env={
                **os.environ,
                "ELODIN_RC_JET_SCRIPT": "aerobatics" if "-JetAerobatics" in cmd else "flyby",
            },
        )
        try:
            while True:
                try:
                    text, _ = proc.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        timed_out = True
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        text, _ = proc.communicate(timeout=5)
                        break
                for name, pid in flight_processes(proc.pid).items():
                    seen[name].add(pid)
                if smi:
                    try:
                        rows = subprocess.check_output(
                            [
                                smi,
                                "--query-gpu=index,utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                            stderr=subprocess.DEVNULL,
                            timeout=2,
                        )
                        for row in rows.splitlines():
                            index, util, mib = map(int, row.split(","))
                            gpu.append([round(time.monotonic() - started, 2), index, util, mib])
                    except (OSError, ValueError, subprocess.SubprocessError):
                        smi = None
        finally:
            left = flight_processes(proc.pid)
            if proc.poll() is None or left:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        cold_cache = cold and any(user_dir.rglob("cesium-request-cache.sqlite"))
    report = {
        "cold_cache": cold_cache,
        "signed_url_logged": "access_token=" in text,
        "exit_code": proc.returncode,
        "timeout": timed_out,
        "elapsed_s": round(time.monotonic() - started, 2),
        "flight_children": {k: sorted(v) for k, v in seen.items()},
        "still_running": left,
    }
    if gpu:
        (out / "gpu.csv").write_text(
            "elapsed_s,gpu,util_pct,vram_mib\n"
            + "".join(",".join(map(str, row)) + "\n" for row in gpu)
        )
        report["gpu"] = {
            i: {
                "peak_util_pct": max(r[2] for r in gpu if r[1] == i),
                "peak_vram_mib": max(r[3] for r in gpu if r[1] == i),
            }
            for i in sorted({r[1] for r in gpu})
        }
    return report, observations(text, out)


def validate(args, out, report, events):
    errors = []
    shots = AERO_SHOTS if args.aerobatics else SHOTS
    fields = [e for e in events if e["event"] == "field"]
    terrain = [e for e in events if e["event"] == "terrain"]
    captures = [e for e in events if e["event"] == "capture"]
    samples = [e for e in events if e["event"] == "tick"]
    kinds = [e["event"] for e in events]
    report.update(
        fields=fields,
        terrain=terrain,
        captures=captures,
        fbwa_armed=kinds.count("armed"),
        engine_errors=kinds.count("engine_error"),
        samples=len(samples),
    )
    if report.get("signed_url_logged"):
        errors.append("Unreal emitted a signed URL. Check the packaged LogCesium settings")
    if report["engine_errors"]:
        errors.append("Unreal reported an engine error")
    if args.http_delay_ms and not report["cold_cache"]:
        errors.append("Did not observe an isolated Cesium request cache")
    if report["exit_code"] or report["timeout"] or "fatal" in kinds:
        errors.append("Game failed or timed out")
    flights = 2 if args.restart else 1
    if report["still_running"] or any(
        len(pids) != flights for pids in report["flight_children"].values()
    ):
        errors.append("Did not observe one clean SITL process pair per flight")
    if len(fields) != flights or kinds.count("restart") != flights - 1:
        errors.append("Unexpected flight or restart count")
    if args.restart and args.aerobatics:
        restart = next((event for event in events if event["event"] == "restart"), {})
        report["restart_pose"] = restart
        if restart.get("mode") != 0 or abs(restart.get("bank", 0)) < 160:
            errors.append("Expected a restart from inverted MANUAL flight")
    if kinds.count("armed") != flights:
        errors.append("Missing ArduPlane FBWA arming confirmation")
    # Match the demo handover and pose tolerances in verify.py.
    if any(
        abs(f["lat"] - 35.350664) > 1e-6
        or abs(f["lon"] + 117.809027) > 1e-6
        or not 0 <= f["roundtrip_m"] < 1e-3
        or abs(f["heading"] - 350) >= 1
        or abs(f["height"] - 300) >= 2
        for f in fields
    ):
        errors.append("Incorrect field coordinates, ECEF round trip, heading or altitude")
    if bool(args.fixture) != ("fixture" in kinds):
        errors.append("Terrain source differs from requested mode")
    if args.usgs and not any(e.get("usgs") for e in events):
        errors.append("Expected the USGS imagery layer")
    if "cesium_error" in kinds:
        errors.append("Cesium logged a terrain or imagery error")
    if not args.fixture and (
        not terrain or any(abs(t["ellipsoid_m"] - t["offset_m"] - 589.274) > 0.01 for t in terrain)
    ):
        errors.append("Missing or inconsistent Cesium field-height sample")
    if (
        [c.get("shot") for c in captures] != list(shots)
        or any(c.get("tiles", 0) < 99 or c.get("height", 0) <= 0.85 for c in captures)
        or any(a.get("tick", 0) >= b.get("tick", 0) for a, b in itertools.pairwise(captures))
    ):
        errors.append("Incomplete, out-of-order or unloaded terrain captures")
    elif args.aerobatics and any(
        not {"bank", "camera_roll", "tick"} <= c.keys() or c.get("valid") not in (0, 1)
        for c in captures
    ):
        errors.append("Missing or nonfinite aerobatic capture telemetry")
    elif args.aerobatics:
        for capture, mode, view in zip(
            captures, (5, 4, 4, 0, 0, 5), (0, 0, 0, 0, 1, 2), strict=True
        ):
            if (
                capture.get("mode") != mode
                or capture.get("requested") != mode
                or capture.get("pending") != 0
                or capture.get("view") != view
                or capture.get("fov") != (90 if view == 2 else 58)
            ):
                errors.append(f"Unconfirmed mode or wrong camera at {capture['shot']}")
        bank = {c["shot"]: abs(c.get("bank", 0)) for c in captures}
        if (
            bank["fbwa"] >= 3
            or bank["acro"] <= 90
            or bank["horizon"] <= 50
            or bank["manual"] < 160
            or bank["aircraft"] < 160
            or bank["fpv"] >= 5
        ):
            errors.append("Expected level, steep, rolling, inverted, inverted and recovered flight")
        if (
            any(abs(c.get("camera_roll", 180)) > 10 for c in captures[:4])
            or abs(captures[4].get("camera_roll", 0)) < 155
            or abs(captures[5].get("camera_roll", 180) - captures[5]["bank"]) > 1
        ):
            errors.append("Camera orientation differs from the selected mount")
    else:
        # Flyby commands 45% of the 45 degree right-bank limit from 4–13 s.
        rolls = {c["shot"]: c.get("bank", 180) for c in captures}
        if abs(rolls["level"]) >= 3 or not 10 < rolls["bank"] < 30 or abs(rolls["gameplay"]) >= 3:
            errors.append("Expected level flight, a right bank near 20 degrees and level recovery")
    for metric in ("fps", "realtime", "late_pct", "input_to_frame_ms"):
        values = [s[metric] for s in samples if metric in s]
        if not values:
            errors.append(f"No {metric} observations")
            continue
        if metric == "realtime" and any(abs(value - 1.0) > 0.05 for value in values):
            errors.append("Simulation speed deviated from real time by more than 5%")
        report[metric] = {
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
        }
    for name in shots:
        try:
            with Image.open(out / f"{name}.png") as image:
                if image.format != "PNG" or image.size != args.size:
                    errors.append(f"{name} has the wrong format or resolution")
                elif max(ImageStat.Stat(image.convert("RGB").resize((96, 54))).stddev) < 2:
                    errors.append(f"{name} is nearly uniform")
        except (OSError, ValueError):
            errors.append(f"{name} is missing or unreadable")
    report.update(errors=errors, passed=not errors)


def main():
    cache = Path(
        os.getenv(
            "RC_JET_CACHE",
            Path.home() / ".cache/rc-jet-flight",
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=cache / "package")
    parser.add_argument(
        "--output",
        type=Path,
        help="Empty output directory (default: new directory under the cache)",
    )
    parser.add_argument(
        "--fixture", type=Path, help="Local terrain fixture for the offline smoke test"
    )
    parser.add_argument(
        "--usgs", action="store_true", help="Stream National Map imagery on the local test mesh"
    )
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument(
        "--fps", type=int, choices=(15, 30, 60), help="Set the Unreal frame-rate cap"
    )
    parser.add_argument(
        "--http-delay-ms",
        type=int,
        default=0,
        help="Start with a fresh Cesium cache and set a minimum Unreal HTTP request time",
    )
    parser.add_argument(
        "--aerobatics",
        action="store_true",
        help="Check six mode and camera views during a roll and inverted flight",
    )
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--timeout", type=int, default=300, help="Maximum elapsed seconds")
    args = parser.parse_args()
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", args.size) or args.timeout <= 0:
        parser.error("Expected --size WIDTHxHEIGHT and a positive --timeout")
    args.size = tuple(map(int, args.size.split("x")))
    rel_launch = (
        "Mac/RcJet.app/Contents/MacOS/RcJet" if sys.platform == "darwin" else "Linux/RcJet.sh"
    )
    launch = args.package.resolve() / rel_launch
    if not os.access(launch, os.X_OK):
        parser.error(f"Build the packaged game first. Missing executable {launch}")
    if not 0 <= args.http_delay_ms <= 1000:
        parser.error("HTTP delay must be between 0 and 1000 ms")
    if args.http_delay_ms and args.fixture and not args.usgs:
        parser.error("HTTP delay requires streaming imagery")
    if args.usgs and not args.fixture:
        parser.error("--usgs is only available with --fixture")
    if args.fixture and not args.fixture.is_file():
        parser.error("The terrain fixture does not exist")
    if not args.fixture and not (Path.home() / ".config/rc-jet/cesium-ion-token").is_file():
        parser.error("Live terrain needs ~/.config/rc-jet/cesium-ion-token")
    cache.mkdir(parents=True, exist_ok=True)
    out = (
        args.output.resolve()
        if args.output
        else Path(tempfile.mkdtemp(dir=cache, prefix="review-")).resolve()
    )
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Output directory must be empty to exclude stale screenshots")
    cmd = [
        str(launch),
        "-RenderOffscreen",
        "-windowed",
        f"-ResX={args.size[0]}",
        f"-ResY={args.size[1]}",
        "-unattended",
        "-nosplash",
        "-NoCrashDialog",
        "-stdout",
        "-FullStdOutLogOutput",
        f"-JetCapture={out}",
    ]
    if args.fixture:
        cmd.append(f"-JetFixture={args.fixture.resolve()}")
    if args.usgs:
        cmd.append("-JetUSGS")
    if args.fps:
        cmd.append(f"-ExecCmds=t.MaxFPS {args.fps}")
    if args.aerobatics:
        cmd.append("-JetAerobatics")
    if args.restart:
        cmd.append("-JetRestartCheck")
    if args.http_delay_ms:
        cmd.append(f"-ini:Engine:[HTTP]:HttpDelayTime={args.http_delay_ms / 1000:.3f}")
    mode = "offline fixture smoke" if args.fixture else "streamed Cesium terrain"
    if args.usgs:
        mode = "local survey with USGS aerial imagery"
    print(f"Reviewing {mode} in {out}", flush=True)
    report, events = run(cmd, args.timeout, out, cache)
    report.update(
        mode=mode,
        resolution=args.size,
        fps_cap=args.fps,
        restart=args.restart,
        aerobatics=args.aerobatics,
    )
    report["http_delay_ms"] = args.http_delay_ms
    validate(args, out, report, events)
    summary = json.dumps(report, indent=2)
    (out / "review.json").write_text(summary + "\n")
    print(summary)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
