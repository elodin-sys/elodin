"""Fly stock ArduPlane through both hosts. Run from build.sh verify."""

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from elodin import determinism

JET = Path(__file__).resolve().parents[1] / "rc-jet"
sys.path.insert(0, str(JET))
from class_d_fallbacks import FALLBACKS  # noqa: E402
from frames import enu_basis, geodetic_to_ecef  # noqa: E402
from scenario import MOJAVE_RC_FIELD as FIELD  # noqa: E402

CACHE = Path(os.environ.get("RC_JET_CACHE", Path.home() / ".cache/rc-jet-flight")).resolve()
RUNTIME = Path(os.environ.get("RC_JET_RUNTIME", CACHE / "sitl")).resolve()
HOST = CACHE / "host/bin/rc-jet"
MANUAL, ACRO, FBWA = 0, 4, 5
SWITCH_TESTS = ("modes", "aerobatics")


def duration(script):
    return 15000 if script in SWITCH_TESTS else 12000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def compare(reference, candidate, ticks):
    result = determinism.compare(reference, candidate, stop_at_first=True)
    if not result["identical"]:
        raise RuntimeError(determinism.describe(result["first_mismatch"]))
    require(result["ticks"] == ticks, "Incomplete flight")
    print(
        f"{candidate.name} matched {reference.name} for {ticks} ticks, root {result['left']['root']}"
    )


def launch(command, env, log):
    with log.open("w") as stream:
        proc = subprocess.run(
            command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=150
        )
    output = log.read_text()
    if proc.returncode or "ArduPlane armed in FBWA" not in output:
        raise RuntimeError(f"{log}\n{output[-3000:]}")


def run(folder, name, script, runtime, reference=False, repeat=False):
    ticks = duration(script)
    env = dict(os.environ, ELODIN_RC_JET_SCRIPT=script, RC_JET_RUNTIME=str(runtime))
    env.pop("ELODIN_RC_JET_LOG_DIR", None)
    witness = folder / f"{name}.native"
    schema = folder / "schema.json"
    if reference:
        ref = folder / f"{name}.elodin"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        launch(
            [sys.executable, JET / "main.py", "run", f"127.0.0.1:{port}"],
            dict(
                env,
                ELODIN_NON_INTERACTIVE="1",
                ELODIN_MAX_TICKS=str(ticks),
                ELODIN_RC_JET_WITNESS=str(ref),
                ELODIN_DB_PATH=str(folder / f"{name}.db"),
            ),
            folder / f"{name}.elodin.log",
        )
        schema.write_text(json.dumps(determinism.inspect(ref)["header"]["schema"]))
    csv = folder / f"{name}.csv"
    command = [HOST, str(ticks), csv]
    if reference or repeat:
        command += [schema, witness]
    launch(command, env, folder / f"{name}.log")
    if reference:
        compare(ref, witness, ticks)
    if repeat:
        compare(folder / f"{script}.native", witness, ticks)
    return check_trace(csv, script)


def check_modes(live, script, bank):
    requested, confirmed = live["requested"], live["confirmed"]
    require(confirmed[0] == FBWA and requested[0] == FBWA, "Handover must be in FBWA")
    require(np.array_equal(live["pending"], requested != confirmed), "Incorrect pending flag")
    require(
        np.ptp(live["throttle"]) == 0 and np.ptp(live["power"][300:]) < 0.002,
        "Throttle discontinuity during mode change",
    )
    changes = np.r_[0, np.flatnonzero(np.diff(requested)) + 1]
    confirmed_at = np.r_[0, np.flatnonzero(np.diff(confirmed)) + 1]
    if script == "modes":
        # 100 ms intermediate selections should not outlast the RC switch debounce.
        expected = [FBWA, ACRO, MANUAL, FBWA, MANUAL, ACRO, FBWA, ACRO, MANUAL]
        require(
            requested[changes].tolist() == expected[:7] + [ACRO, MANUAL, FBWA] + expected[7:],
            "Missing rapid switch requests",
        )
        require(np.array_equal(changes[7:10], [4200, 4230, 4260]), "Rapid cycling timing")
        require(np.all(confirmed[4200:4800] == FBWA), "Debounced switch latched a transient mode")
        changes = np.delete(changes, [7, 8, 9])
        require(
            len(confirmed_at) > 1 and 0 < live["roll"][confirmed_at[1]] < 0.1,
            "First transition must occur under nonzero stick input",
        )
        require(
            np.allclose(live["elevator"][5700:6000], np.deg2rad(-0.2))
            and np.allclose(live["aileron"][5700:6000], 0)
            and np.allclose(live["rudder"][5700:6000], 0),
            "MANUAL neutral trim",
        )
        for start, stick, cmd, surface, limit in (
            (6000, "roll", "aileron", "da", 25),
            (6300, "pitch", "elevator", "de", -25),
            (6600, "yaw", "rudder", "dr", -30),
        ):
            for sign in (1, -1):
                # Leave the physical servos time to slew and settle.
                i = start + (89 if sign == 1 else 179)
                stop = np.deg2rad(sign * limit)
                require(
                    confirmed[i] == MANUAL
                    and live[stick][i] == sign
                    and np.isclose(live[cmd][i], stop)
                    and live[surface][i] / stop > 0.97,
                    f"Wrong MANUAL direction or travel for {stick} {sign:+}",
                )
    else:
        expected = [FBWA, ACRO, FBWA, MANUAL, FBWA]
        rotation = np.rad2deg(np.unwrap(np.deg2rad(bank)))[confirmed == ACRO]
        require(len(rotation) and rotation[-1] - rotation[0] > 360, "Incomplete ACRO roll")
        inverted = slice(4380, 4620)
        require(
            np.all(confirmed[inverted] == MANUAL)
            and np.all(live["roll"][inverted] == 0)
            and np.all(np.abs(bank[inverted]) > 165),
            "No sustained hands-off inversion",
        )
        require(abs(bank[-1]) < 3 and confirmed[-1] == FBWA, "Missing FBWA recovery")
        print(
            f"ACRO rotation {rotation[-1] - rotation[0]:.1f}°, centered MANUAL bank "
            f"{np.min(abs(bank[inverted])):.1f}° or more"
        )
    require(
        requested[changes].tolist() == expected and confirmed[confirmed_at].tolist() == expected,
        "ArduPlane did not confirm the expected flight modes",
    )
    delays = (confirmed_at[1:] - changes[1:]) / 300
    require(np.all((delays > 0) & (delays < 1.5)), "Missing or late mode acknowledgement")
    print(
        f"{script}: {len(delays)} transitions, confirmation {delays.min():.3f}–{delays.max():.3f} s"
    )


def check_trace(csv, script):
    ticks = duration(script)
    data = np.genfromtxt(csv, delimiter=",", names=True)
    require(len(data) == ticks and np.array_equal(data["tick"], np.arange(ticks)), "Missing ticks")
    require(np.isfinite(data.view(float)).all(), "Nonfinite dynamics")
    require(np.isin(data["valid"], [0, 1]).all(), "Invalid aerodynamic validity flag")
    require(np.array_equal(data["fbwa"], data["confirmed"] == FBWA), "FBWA status mismatch")
    if script not in SWITCH_TESTS:
        require(np.all(data["valid"] == 1), "Outside cruise envelope")
        require(np.all(data["fbwa"] >= data["armed"]), "Armed outside FBWA")
    require(np.allclose(data["dt"], 1 / 300), "Expected 300 Hz")
    live = data[data["live"] == 1]
    require(len(live) > 3600 and np.all(live["armed"] == 1), "No sustained handover")
    require(np.array_equal(live["elapsed"], np.arange(len(live))), "Broken controller clock")
    if script in ("roll", "pitch", "yaw", "throttle"):
        pulse = (live["elapsed"] >= 600) & (live["elapsed"] < 900)
        base = live[script][0]
        require(
            pulse.sum() == 300 and np.allclose(live[script], base + 0.2 * pulse),
            f"Unexpected {script} stick trace",
        )
    servos = FALLBACKS.actuators
    for cmd, pos, limit in (
        ("elevator", "de", servos.max_deflection_deg),
        ("aileron", "da", servos.max_deflection_deg),
        ("rudder", "dr", servos.max_rudder_deflection_deg),
    ):
        for key in (cmd, pos):
            require(np.abs(data[key]).max() <= np.deg2rad(limit) + 1e-9, f"Excess {key} travel")
    require(np.all((live["power"] >= 0) & (live["power"] <= 1)), "Throttle outside [0, 1]")

    lat, lon = np.deg2rad([FIELD.lat_deg, FIELD.lon_deg])
    east, north, up = np.asarray(enu_basis(lat, lon))
    origin = np.asarray(geodetic_to_ecef(lat, lon, FIELD.field_elevation_m))
    xyz = np.column_stack([live[k] for k in ("x", "y", "z")])
    height = (xyz - origin) @ up
    x, y, z, w = (live[k] for k in ("qx", "qy", "qz", "qw"))
    forward = np.column_stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    left = np.column_stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    bank = np.rad2deg(np.arctan2(left @ up, np.cross(forward, left) @ up))
    pitch = np.rad2deg(np.arcsin(forward @ up))
    yaw = np.rad2deg(np.unwrap(np.arctan2(forward @ east, forward @ north)))
    require(
        abs(height[0] - 300) < 2 and abs(bank[0]) < 1 and abs(yaw[0] + 10) < 1,
        "Unexpected handover pose",
    )
    if script in SWITCH_TESTS:
        require(height.min() > 0.85 and live["airspeed"].min() > 0, "Lost flight before test end")
        check_modes(live, script, bank)
        print(f"{script}: {np.sum(live['valid'] == 0)} ticks outside aerodynamic envelope")
    else:
        require(np.all((live["airspeed"] > 32) & (live["airspeed"] < 45)), "Lost cruise airspeed")
    if script == "neutral":
        require(np.abs(bank).max() < 2 and np.ptp(height) < 5, "Unstable neutral flight")
    elif script == "roll":
        require(5 < bank.max() < 15 and abs(bank[-1]) < 1, "Roll direction or recovery")
    elif script == "pitch":
        require(pitch.max() - pitch[0] > 2, "No pitch-up response")
    elif script == "yaw":
        require(yaw.max() - yaw[0] > 2, "No right yaw response")
    elif script == "throttle":
        require(live["power"].max() > 0.39 and live["spool"].max() > 0.3, "No engine response")
    peak = np.rad2deg(live["aileron"][600:900]).max()
    print(
        f"{csv.stem}: height {height.min():.2f}–{height.max():.2f} m, bank {bank.max():.2f}°, "
        f"final {bank[-1]:.2f}°, peak pulse aileron {peak:.2f}°",
        flush=True,
    )
    return peak


def main():
    with tempfile.TemporaryDirectory(prefix="rc-jet-parity-", dir=CACHE) as tmp:
        work = Path(tmp)
        baseline = run(work, "roll", "roll", RUNTIME, reference=True)
        run(work, "repeat", "roll", RUNTIME, repeat=True)
        for script in ("neutral", "pitch", "yaw", "throttle"):
            run(work, script, script, RUNTIME)
        for script in SWITCH_TESTS:
            run(work, script, script, RUNTIME, reference=True)
            run(work, f"{script}-repeat", script, RUNTIME, repeat=True)
        for directory in ("bin", "lib"):
            (work / directory).symlink_to(RUNTIME / directory, target_is_directory=True)
        profile = (RUNTIME / "bdx.parm").read_text()
        changed = profile.replace("RLL_RATE_FF 0.345\n", "RLL_RATE_FF 0.080\n")
        require(profile != changed, "Baseline roll gain not found")
        (work / "bdx.parm").write_text(changed)
        reduced = run(work, "reduced", "roll", work, reference=True)
        require(0 < reduced < 0.8 * baseline, "Reduced feed-forward did not reduce the response")
    subprocess.run([sys.executable, JET / "sitl/verify.py"], check=True)


if __name__ == "__main__":
    main()
