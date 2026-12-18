"""Exercise the installed SITL runtime through the exported host, without the editor."""

import argparse
import csv
import ctypes
import math
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CACHE = Path(os.environ.get("RC_JET_CACHE", Path.home() / ".cache/rc-jet-flight"))
RUNTIME = Path(os.environ.get("RC_JET_RUNTIME", CACHE / "sitl")).resolve()
HOST = CACHE / "host/bin/rc-jet"
CHILDREN = {"arduplane", "rc-jet-controller"}
IS_LINUX = sys.platform == "linux"


def pid_handle(pid: int) -> int:
    # Some standalone Python builds omit pidfd bindings even on current Linux.
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    fd = ctypes.CDLL(None, use_errno=True).pidfd_open(pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "pidfd_open")
    return fd


def interrupt(handle: int):
    if not IS_LINUX:
        os.kill(handle, signal.SIGKILL)
        return
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(handle, signal.SIGKILL)
    elif ctypes.CDLL(None, use_errno=True).pidfd_send_signal(handle, signal.SIGKILL, None, 0):
        raise OSError(ctypes.get_errno(), "pidfd_send_signal")


def child_exited(name: str, handle: int) -> bool:
    if IS_LINUX:
        return bool(select.select([handle], [], [], 0)[0])
    out = subprocess.run(
        ["ps", "-p", str(handle), "-o", "comm="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return not out or Path(out).name != name


def children(process: subprocess.Popen) -> dict[str, int]:
    """Get handles to exactly this host's children before injecting a failure."""
    until = time.monotonic() + 10
    if IS_LINUX:
        path = Path(f"/proc/{process.pid}/task/{process.pid}/children")
        while time.monotonic() < until and process.poll() is None:
            try:
                pids = {
                    Path(f"/proc/{pid}/exe").resolve(strict=True).name: int(pid)
                    for pid in path.read_text().split()
                }
            except FileNotFoundError:
                continue  # Between fork and exec.
            if pids.keys() == CHILDREN:
                return {name: pid_handle(pid) for name, pid in pids.items()}
            time.sleep(0.005)
    else:
        while time.monotonic() < until and process.poll() is None:
            out = subprocess.run(
                ["ps", "-axo", "pid=,ppid=,comm="],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            pids = {}
            for line in out.splitlines():
                parts = line.split(None, 2)
                if len(parts) == 3 and int(parts[1]) == process.pid:
                    name = Path(parts[2].strip()).name
                    if name in CHILDREN:
                        pids[name] = int(parts[0])
            if pids.keys() == CHILDREN:
                return pids
            time.sleep(0.01)
    raise RuntimeError("The native host did not start both SITL children")


def ignore_sigchld():
    # Exercise hosts whose SIGCHLD disposition already reaps exited children.
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)


def check_dataflash(root: Path, handover: dict[str, str]):
    from pymavlink import DFReader

    (log,) = root.glob("logs/rc-jet-*/logs/*.BIN")
    reader = DFReader.DFReader_binary(str(log))
    rows = {
        name: []
        for name in ("ACC", "GYR", "PIDR", "PIDP", "PM", "ARM", "ATT", "XKF4", "ARSP", "CTUN")
    }
    while message := reader.recv_msg():
        name = message.get_type()
        if name not in rows:
            continue
        if name in ("ACC", "GYR", "ARSP") and message.I != 0:
            continue
        rows[name].append(message)

    # The JSON backend accumulates microseconds. Compare actual raw sample
    # times with the rate PID logs, independent of filtered IMU.GHz/AHz.
    for name, step in (("GYR", 3333), ("ACC", 3333), ("PIDR", 9999), ("PIDP", 9999)):
        times = [getattr(m, "SampleUS", m.TimeUS) for m in rows[name] if 24e6 <= m.TimeUS < 32e6]
        if len(times) < 7e6 / step or any(b - a != step for a, b in zip(times, times[1:])):
            raise RuntimeError(f"Expected continuous {name} data every {step} µs around handover")
        print(f"{name} recorded every {step} µs ({1e6 / step:.2f} Hz)")

    live_us = int(handover["tick"]) * float(handover["dt"]) * 1e6

    def nearest(name, limit=100_000):
        if not rows[name]:
            raise RuntimeError(f"Missing DataFlash {name} records")
        message = min(rows[name], key=lambda m: abs(m.TimeUS - live_us))
        if abs(message.TimeUS - live_us) > limit:
            raise RuntimeError(f"No {name} record near handover")
        return message

    perf = nearest("PM", 5e6)
    if perf.LR != 100 or perf.NLon:
        raise RuntimeError("Unexpected main-loop rate or long loops near handover")
    arm = nearest("ARM", 2e6)
    if not arm.ArmState or arm.Forced or not arm.ArmChecks:
        raise RuntimeError("Expected a normal arm with checks enabled")
    # AP_Nav_Common.h nav_filter_status flags: attitude, velocity, absolute
    # horizontal position, vertical position and GPS aiding.
    required = 0b110111 | (1 << 13)
    ekf = nearest("XKF4")
    if nearest("ATT").AEKF != 3 or ekf.FS or (ekf.SS & required) != required:
        raise RuntimeError("EKF3 was not healthy and GPS-aided at handover")
    pitot = nearest("ARSP")
    expected = float(handover["airspeed"]) / nearest("CTUN").E2T
    if not pitot.H or not pitot.U or not math.isclose(pitot.Airspeed, expected, abs_tol=0.5):
        raise RuntimeError("Unhealthy or inconsistent airspeed at handover")
    print(f"EKF3 GPS-aided, measured {pitot.Airspeed:.2f} m/s EAS, expected {expected:.2f} m/s")


def run(root: Path, kill: str | None = None, dataflash=False):
    csv_file = root / "trace.csv"
    env = dict(os.environ, RC_JET_RUNTIME=str(root), ELODIN_RC_JET_SCRIPT="roll")
    if dataflash:
        env["ELODIN_RC_JET_LOG_DIR"] = str(root / "logs")
    else:
        env.pop("ELODIN_RC_JET_LOG_DIR", None)
    process = subprocess.Popen(
        [HOST, "10000", csv_file],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        preexec_fn=ignore_sigchld,
    )
    handles = {}
    try:
        handles = children(process)
        if kill == "host":
            process.kill()
            process.wait(timeout=5)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not all(
                child_exited(name, handle) for name, handle in handles.items()
            ):
                time.sleep(0.02)
            log = ""
        else:
            if kill:
                interrupt(handles[kill])
            log, _ = process.communicate(timeout=30)
        for name, handle in handles.items():
            if not child_exited(name, handle):
                raise RuntimeError(f"{name} survived its host")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if IS_LINUX:
            for handle in handles.values():
                os.close(handle)

    if kill == "host":
        print("Both children exited after abrupt host termination (SIGKILL)")
        return
    if kill:
        expected = "ArduPlane" if kill == "arduplane" else "controller"
        if process.returncode != 1 or expected not in log or "armed in FBWA" in log:
            raise RuntimeError(f"Unexpected response to losing {kill}\n{log}")
        print(f"Stopped and reaped both children after the loss of {kill}")
        return
    if process.returncode or "ArduPlane armed in FBWA, controller ready" not in log:
        raise RuntimeError(f"Normal flight failed\n{log}")
    with csv_file.open() as stream:
        handover = next((row for row in csv.DictReader(stream) if float(row["live"])), None)
    if not handover or any(float(handover[key]) != 1 for key in ("armed", "fbwa", "valid")):
        raise RuntimeError("Expected an armed, valid FBWA handover")
    print("Both children exited after a normal flight")
    if dataflash:
        check_dataflash(root, handover)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataflash", action="store_true", help="check onboard timing and EKF3 using pymavlink"
    )
    args = parser.parse_args()
    if not HOST.is_file():
        raise SystemExit("Build the host with bash examples/rc-jet-unreal/build.sh native")
    with tempfile.TemporaryDirectory(prefix="rc-jet-check-") as tmp:
        root = Path(tmp)
        for directory in ("bin", "lib"):
            (root / directory).symlink_to(RUNTIME / directory, target_is_directory=True)
        profile = (RUNTIME / "bdx.parm").read_text()
        if args.dataflash:
            # Plane-4.7.1 default logging plus raw IMU and full-rate attitude.
            # Change only this temporary copy, never the staged profile.
            profile += f"\nLOG_BITMASK {65535 | (1 << 19) | (1 << 20)}\n"
        (root / "bdx.parm").write_text(profile)
        run(root, dataflash=args.dataflash)
        for name in sorted(CHILDREN):
            run(root, kill=name)
        run(root, kill="host")


if __name__ == "__main__":
    main()
