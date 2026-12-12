"""Tests for the pre_commit migration, NativeStepHook parity, fail-fast, and witnesses."""

from __future__ import annotations

import ast
import ctypes
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import elodin as el
import jax.numpy as jnp
import numpy as np
import pytest

from comms import FDMPacket, RCPacket, ServoPacket, build_fdm_from_components
from config import DroneConfig
from controls import SemanticControl, semantic_to_rc
from race_runtime import RaceTelemetry
from sensors import IMU, create_sensor_system
from sim import Drone, create_physics_system

EXAMPLE = Path(__file__).resolve().parents[1]
HOOK_LIBRARY = (
    EXAMPLE
    / "hook/build/release"
    / (
        "libbetaflight_sitl_hook.dylib"
        if sys.platform == "darwin"
        else "libbetaflight_sitl_hook.so"
    )
)


def _free_port_block(stride: int = 4, kind: int = socket.SOCK_DGRAM) -> int:
    start = 24000 if kind == socket.SOCK_STREAM else 28000
    for port in range(start, start + 4000, stride):
        socks = []
        try:
            for offset in range(stride):
                s = socket.socket(socket.AF_INET, kind)
                s.bind(("127.0.0.1", port + offset))
                socks.append(s)
            return port
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("no free port block available")


class _DeterministicBetaflightStub:
    """In-process deterministic responder speaking Betaflight's exact UDP wire format."""

    def __init__(
        self, state_port: int, rc_port: int, pwm_port: int, *, stop_after: int | None = None
    ):
        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.bind(("127.0.0.1", state_port))
        self.state_sock.settimeout(0.05)

        self.rc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rc_sock.bind(("127.0.0.1", rc_port))
        self.rc_sock.settimeout(0.05)

        self.pwm_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.pwm_addr = ("127.0.0.1", pwm_port)
        self.stop_after = stop_after
        self.received_fdm: list[bytes] = []
        self.received_rc: list[bytes] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.state_sock.close()
        self.rc_sock.close()
        self.pwm_sock.close()

    def _run(self) -> None:
        step = 0
        while not self._stop.is_set():
            try:
                fdm_raw, _ = self.state_sock.recvfrom(256)
            except socket.timeout:
                continue
            try:
                rc_raw, _ = self.rc_sock.recvfrom(256)
            except socket.timeout:
                rc_raw = b""
            self.received_fdm.append(fdm_raw)
            self.received_rc.append(rc_raw)
            step += 1
            if self.stop_after is not None and step > self.stop_after:
                continue
            # Deterministic motor response derived purely from incoming FDM timestamp & RC throttle.
            fdm_ts = struct.unpack("<d", fdm_raw[:8])[0]
            thr_pwm = struct.unpack("<H", rc_raw[12:14])[0] if len(rc_raw) >= 14 else 1000
            base = float(np.clip((thr_pwm - 1000) / 1000.0 * 0.5 + 0.05 * np.sin(fdm_ts), 0.0, 1.0))
            motors = struct.pack("<4f", base, base + 0.01, base + 0.02, base + 0.03)
            self.pwm_sock.sendto(motors, self.pwm_addr)


def _build_mini_world(config: DroneConfig):
    world = el.World()
    init_rc = semantic_to_rc(SemanticControl(angle_mode=False)).as_array()
    drone = world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    linear=jnp.array(config.initial_position),
                    angular=el.Quaternion(jnp.array(config.initial_quaternion)),
                ),
                world_vel=el.SpatialMotion(
                    linear=jnp.array(config.initial_velocity),
                    angular=jnp.array(config.initial_angular_velocity),
                ),
                inertia=el.SpatialInertia(
                    mass=config.mass,
                    inertia=jnp.array(config.inertia_diagonal),
                ),
            ),
            Drone(rc_command=jnp.array(init_rc, dtype=jnp.uint16)),
            IMU(),
            RaceTelemetry(),
        ],
        name="drone",
    )
    system = create_physics_system(config) | create_sensor_system(config)
    exchange = world.prepare_batch(
        {
            "accel": world.prepare_component("accel", [drone]),
            "gyro": world.prepare_component("gyro", [drone]),
            "world_pos": world.prepare_component("world_pos", [drone]),
            "world_vel": world.prepare_component("world_vel", [drone]),
            "rc_command": world.prepare_component("rc_command", [drone], access="write"),
            "motor_command": world.prepare_component("motor_command", [drone], access="write"),
        }
    )
    witness = world.prepare_witness(
        {"exchange": exchange},
        channels={
            "betaflight.fdm": (exchange, FDMPacket.SIZE),
            "betaflight.rc": (exchange, RCPacket.SIZE),
            "betaflight.motors": (exchange, 4 * 8),
        },
        external={"betaflight.servo_reply": (exchange, ServoPacket.SIZE)},
        stages=["after_systems", "after_hook:0", "after_commit"],
    )
    return world, system, exchange, witness


def test_native_and_python_pre_commit_hooks_share_identical_blake3_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    if not HOOK_LIBRARY.is_file():
        pytest.skip(
            "native hook library not built; run python3 examples/betaflight-sitl/hook/build.py"
        )

    tcp_native = _free_port_block(4, socket.SOCK_STREAM)
    monkeypatch.setattr(sys, "argv", ["test_pre_commit.py", "run", f"127.0.0.1:{tcp_native}"])
    cfg = DroneConfig(simulation_rate=8000.0, simulation_time=0.01)
    cfg.set_as_global()
    ticks = 64

    # 1. Run with NativeStepHook
    base_port = _free_port_block(4)
    state_port, rc_port, pwm_port = base_port, base_port + 1, base_port + 2
    stub_native = _DeterministicBetaflightStub(state_port, rc_port, pwm_port)
    stub_native.start()
    native_witness = tmp_path / "native.witness"
    native_receipt: list[dict] = []
    old_env = os.environ.copy()
    try:
        os.environ.update(
            {
                "ELODIN_SIM_WARMUP_TICKS": "2",
                "ELODIN_BF_HOST": "127.0.0.1",
                "ELODIN_BF_STATE_PORT": str(state_port),
                "ELODIN_BF_RC_PORT": str(rc_port),
                "ELODIN_BF_PWM_PORT": str(pwm_port),
                "ELODIN_BF_DT_S": f"{cfg.dt:.17g}",
                "ELODIN_BF_WARMUP_S": "0.0",
                "ELODIN_BF_BOOT_WAIT_MS": "0",
                "ELODIN_BF_TIMEOUT_MS": "250",
                "ELODIN_BF_FAIL_FAST": "1",
                "ELODIN_BF_SCRIPTED_NATIVE": "1",
                "ELODIN_BF_INITIAL_ANGLE": "0",
                "ELODIN_BF_BOOT_GRACE_S": "0.002",
                "ELODIN_BF_ARM_DURATION_S": "0.002",
                "ELODIN_BF_THROTTLE_DURATION_S": "0.01",
                "ELODIN_BF_FLIGHT_THROTTLE": "0.4",
            }
        )
        world_n, sys_n, ex_n, wit_n = _build_mini_world(cfg)
        hook_n = el.NativeStepHook.load(
            str(HOOK_LIBRARY), input=ex_n, symbol="betaflight_step", workers=1
        )
        world_n.run(
            sys_n,
            simulation_rate=cfg.pid_rate,
            generate_real_time=False,
            max_ticks=ticks,
            pre_commit=[hook_n],
            db_path=str(tmp_path / "db_native"),
            interactive=False,
            start_timestamp=0,
            determinism_trace=el.DeterminismTrace(str(native_witness), wit_n, raw=True),
            on_receipt=native_receipt.append,
        )
    finally:
        stub_native.stop()
        os.environ.clear()
        os.environ.update(old_env)

    assert native_receipt and native_receipt[0]["sync"]["commits"] == "write_behind"
    assert native_receipt[0]["sync"]["rows_pulled"] == 0
    assert native_receipt[0]["failed_hook"] is None

    # 2. Run identical simulation with Python pre_commit hook
    tcp_py = _free_port_block(4, socket.SOCK_STREAM)
    monkeypatch.setattr(sys, "argv", ["test_pre_commit.py", "run", f"127.0.0.1:{tcp_py}"])
    base_port_py = _free_port_block(4)
    state_p, rc_p, pwm_p = base_port_py, base_port_py + 1, base_port_py + 2
    stub_py = _DeterministicBetaflightStub(state_p, rc_p, pwm_p)
    stub_py.start()
    py_witness = tmp_path / "python.witness"
    py_receipt: list[dict] = []

    sock_state = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_rc = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_pwm = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_pwm.bind(("127.0.0.1", pwm_p))
    sock_pwm.settimeout(0.25)

    def py_hook(tick: int, ctx: el.WorldStepContext) -> None:
        t_sim = tick * cfg.dt
        with ctx.batch(ex_p) as view:
            fdm = build_fdm_from_components(
                view.world_pos[0], view.world_vel[0], view.accel[0], view.gyro[0], t_sim
            )
            fdm_bytes = fdm.pack()
            ch = np.full(16, 1500, dtype=np.uint16)
            ch[:6] = view.rc_command[0]
            rc_bytes = RCPacket(timestamp=t_sim, channels=ch).pack()
            ctx.witness_bytes(
                "betaflight.fdm", np.frombuffer(fdm_bytes, dtype=np.uint8).reshape(1, -1)
            )
            ctx.witness_bytes(
                "betaflight.rc", np.frombuffer(rc_bytes, dtype=np.uint8).reshape(1, -1)
            )
            sock_state.sendto(fdm_bytes, ("127.0.0.1", state_p))
            sock_rc.sendto(rc_bytes, ("127.0.0.1", rc_p))
            raw_reply, _ = sock_pwm.recvfrom(ServoPacket.SIZE)
            ctx.witness_bytes(
                "betaflight.servo_reply", np.frombuffer(raw_reply, dtype=np.uint8).reshape(1, -1)
            )
            motors = ServoPacket.from_bytes(raw_reply).motor_speed.astype(np.float64)
            view.motor_command[0] = motors
            ctx.witness_bytes("betaflight.motors", motors.view(np.uint8).reshape(1, -1))
            if t_sim < 0.002:
                next_rc = semantic_to_rc(SemanticControl(angle_mode=False)).as_array()
            elif t_sim < 0.004:
                next_rc = semantic_to_rc(SemanticControl(armed=True, angle_mode=False)).as_array()
            else:
                next_rc = semantic_to_rc(
                    SemanticControl(throttle=0.4, armed=True, angle_mode=False)
                ).as_array()
            view.rc_command[0] = next_rc

    try:
        world_p, sys_p, ex_p, wit_p = _build_mini_world(cfg)
        world_p.run(
            sys_p,
            simulation_rate=cfg.pid_rate,
            generate_real_time=False,
            max_ticks=ticks,
            pre_commit=[py_hook],
            db_path=str(tmp_path / "db_python"),
            interactive=False,
            start_timestamp=0,
            determinism_trace=el.DeterminismTrace(str(py_witness), wit_p, raw=True),
            on_receipt=py_receipt.append,
        )
    finally:
        sock_state.close()
        sock_rc.close()
        sock_pwm.close()
        stub_py.stop()

    # 3. Cryptographic BLAKE3 witness equality across Native Rust and Python hooks!
    cmp = el.determinism.compare(str(native_witness), str(py_witness), stop_at_first=True)
    assert cmp["identical"] is True, f"Native vs Python witness diverged: {cmp}"
    assert cmp["ticks"] == ticks
    assert stub_native.received_fdm == stub_py.received_fdm
    assert stub_native.received_rc == stub_py.received_rc

    # 4. Offline NativeStepHook replay without any Betaflight process or sockets!
    old_env = os.environ.copy()
    try:
        os.environ.update(
            {
                "ELODIN_BF_DT_S": f"{cfg.dt:.17g}",
                "ELODIN_BF_WARMUP_S": "0.0",
                "ELODIN_BF_BOOT_WAIT_MS": "0",
                "ELODIN_BF_SCRIPTED_NATIVE": "1",
                "ELODIN_BF_INITIAL_ANGLE": "0",
                "ELODIN_BF_BOOT_GRACE_S": "0.002",
                "ELODIN_BF_ARM_DURATION_S": "0.002",
                "ELODIN_BF_THROTTLE_DURATION_S": "0.01",
                "ELODIN_BF_FLIGHT_THROTTLE": "0.4",
            }
        )
        replay = el.determinism.replay_hook(
            str(native_witness), str(HOOK_LIBRARY), "betaflight_step"
        )
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    assert replay["first_mismatch"] is None
    assert replay["ticks"] == ticks


def test_native_pre_commit_fails_fast_on_lost_betaflight_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    if not HOOK_LIBRARY.is_file():
        pytest.skip("native hook library not built")

    tcp_ff = _free_port_block(4, socket.SOCK_STREAM)
    monkeypatch.setattr(sys, "argv", ["test_pre_commit.py", "run", f"127.0.0.1:{tcp_ff}"])
    cfg = DroneConfig(simulation_rate=8000.0, simulation_time=0.01)
    cfg.set_as_global()
    base_port = _free_port_block(4)
    state_port, rc_port, pwm_port = base_port, base_port + 1, base_port + 2
    stub = _DeterministicBetaflightStub(state_port, rc_port, pwm_port, stop_after=5)
    stub.start()
    receipts: list[dict] = []
    old_env = os.environ.copy()
    try:
        os.environ.update(
            {
                "ELODIN_BF_HOST": "127.0.0.1",
                "ELODIN_BF_STATE_PORT": str(state_port),
                "ELODIN_BF_RC_PORT": str(rc_port),
                "ELODIN_BF_PWM_PORT": str(pwm_port),
                "ELODIN_BF_DT_S": f"{cfg.dt:.17g}",
                "ELODIN_BF_WARMUP_S": "0.0",
                "ELODIN_BF_BOOT_WAIT_MS": "0",
                "ELODIN_BF_TIMEOUT_MS": "50",
                "ELODIN_BF_FAIL_FAST": "1",
                "ELODIN_BF_SCRIPTED_NATIVE": "1",
            }
        )
        world, system, ex, _ = _build_mini_world(cfg)
        hook = el.NativeStepHook.load(
            str(HOOK_LIBRARY), input=ex, symbol="betaflight_step", workers=1
        )
        with pytest.raises(RuntimeError, match="betaflight_step"):
            world.run(
                system,
                simulation_rate=cfg.pid_rate,
                generate_real_time=False,
                max_ticks=50,
                pre_commit=[hook],
                db_path=str(tmp_path / "db_failfast"),
                interactive=False,
                start_timestamp=0,
                on_receipt=receipts.append,
            )
    finally:
        stub.stop()
        os.environ.clear()
        os.environ.update(old_env)

    assert receipts
    failed = receipts[0].get("failed_hook")
    assert failed is not None, f"expected failed_hook in receipt, got: {receipts[0]}"
    assert failed["name"] == "betaflight_step"
    assert failed["committed"] is False
    assert receipts[0]["cycles"] == 5


def test_native_timeout_status_and_mission_propagation_when_fail_fast_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    if not HOOK_LIBRARY.is_file():
        pytest.skip("native hook library not built")

    # Load main.py's real _read_native_step_status helper via AST (same pattern as test_c1_contracts).
    main_src = (EXAMPLE / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_read_native_step_status"
    )
    ns = {
        "ctypes": ctypes,
        "HOOK_LIBRARY": HOOK_LIBRARY,
        "_native_status_cache": [None, None],
        "_native_tick_out": ctypes.c_uint64(0),
        "_native_ok_out": ctypes.c_uint32(0),
        "_native_steps_out": ctypes.c_uint64(0),
        "_native_timeouts_out": ctypes.c_uint64(0),
    }
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(EXAMPLE / "main.py"), "exec"), ns)
    read_native_step_status = ns["_read_native_step_status"]

    tcp_port = _free_port_block(4, socket.SOCK_STREAM)
    monkeypatch.setattr(sys, "argv", ["test_pre_commit.py", "run", f"127.0.0.1:{tcp_port}"])
    cfg = DroneConfig(simulation_rate=8000.0, simulation_time=0.01)
    cfg.set_as_global()
    base_port = _free_port_block(4)
    state_port, rc_port, pwm_port = base_port, base_port + 1, base_port + 2
    stub = _DeterministicBetaflightStub(state_port, rc_port, pwm_port, stop_after=3)
    stub.start()
    observed: list[tuple[int, bool, int]] = []

    def observer_hook(tick: int, _ctx: el.WorldStepContext) -> None:
        ok, steps = read_native_step_status(tick)
        observed.append((tick, ok, steps))

    old_env = os.environ.copy()
    try:
        os.environ.update(
            {
                "ELODIN_BF_HOST": "127.0.0.1",
                "ELODIN_BF_STATE_PORT": str(state_port),
                "ELODIN_BF_RC_PORT": str(rc_port),
                "ELODIN_BF_PWM_PORT": str(pwm_port),
                "ELODIN_BF_DT_S": f"{cfg.dt:.17g}",
                "ELODIN_BF_WARMUP_S": "0.0",
                "ELODIN_BF_BOOT_WAIT_MS": "0",
                "ELODIN_BF_TIMEOUT_MS": "40",
                "ELODIN_BF_FAIL_FAST": "0",
                "ELODIN_BF_SCRIPTED_NATIVE": "0",
            }
        )
        world, system, ex, _ = _build_mini_world(cfg)
        hook = el.NativeStepHook.load(
            str(HOOK_LIBRARY), input=ex, symbol="betaflight_step", workers=1
        )
        world.run(
            system,
            simulation_rate=cfg.pid_rate,
            generate_real_time=False,
            max_ticks=6,
            pre_commit=[hook, observer_hook],
            db_path=str(tmp_path / "db_timeout_status"),
            interactive=False,
            start_timestamp=0,
        )
    finally:
        stub.stop()
        os.environ.clear()
        os.environ.update(old_env)

    assert observed == [
        (0, True, 1),
        (1, True, 2),
        (2, True, 3),
        (3, False, 3),
        (4, False, 3),
        (5, False, 3),
    ]


def test_python_and_native_pre_commit_agree_on_fail_fast_after_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    if not HOOK_LIBRARY.is_file():
        pytest.skip("native hook library not built")

    # 1. Native hook: 2 warmup responses followed by timeout on tick 0 must fail fast.
    tcp_port = _free_port_block(4, socket.SOCK_STREAM)
    monkeypatch.setattr(sys, "argv", ["test_pre_commit.py", "run", f"127.0.0.1:{tcp_port}"])
    cfg = DroneConfig(simulation_rate=8000.0, simulation_time=0.01)
    cfg.set_as_global()
    base_port = _free_port_block(4)
    state_port, rc_port, pwm_port = base_port, base_port + 1, base_port + 2
    stub = _DeterministicBetaflightStub(state_port, rc_port, pwm_port, stop_after=2)
    stub.start()
    receipts: list[dict] = []
    old_env = os.environ.copy()
    try:
        os.environ.update(
            {
                "ELODIN_BF_HOST": "127.0.0.1",
                "ELODIN_BF_STATE_PORT": str(state_port),
                "ELODIN_BF_RC_PORT": str(rc_port),
                "ELODIN_BF_PWM_PORT": str(pwm_port),
                "ELODIN_BF_DT_S": f"{cfg.dt:.17g}",
                "ELODIN_BF_WARMUP_S": f"{2 * cfg.dt:.17g}",
                "ELODIN_BF_BOOT_WAIT_MS": "0",
                "ELODIN_BF_TIMEOUT_MS": "50",
                "ELODIN_BF_FAIL_FAST": "1",
                "ELODIN_BF_SCRIPTED_NATIVE": "1",
            }
        )
        world, system, ex, _ = _build_mini_world(cfg)
        hook = el.NativeStepHook.load(
            str(HOOK_LIBRARY), input=ex, symbol="betaflight_step", workers=1
        )
        with pytest.raises(RuntimeError, match="betaflight_step"):
            world.run(
                system,
                simulation_rate=cfg.pid_rate,
                generate_real_time=False,
                max_ticks=10,
                pre_commit=[hook],
                db_path=str(tmp_path / "db_warmup_ff"),
                interactive=False,
                start_timestamp=0,
                on_receipt=receipts.append,
            )
    finally:
        stub.stop()
        os.environ.clear()
        os.environ.update(old_env)

    assert receipts and receipts[0]["failed_hook"]["name"] == "betaflight_step"
    assert receipts[0]["cycles"] == 0

    # 2. Python pre_commit hook (extracted from main.py): identical rule after warmup_responses > 0.
    from dataclasses import dataclass
    from types import SimpleNamespace
    from controls import DelayedRcCommand
    from sensors import SensorDataBuffer

    main_src = (EXAMPLE / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.ClassDef) and n.name == "SITLState")
        or (isinstance(n, ast.FunctionDef) and n.name == "_sitl_pre_commit_exchange")
    ]

    class _DummyView:
        def __init__(self):
            self.accel = np.zeros((1, 3), dtype=np.float64)
            self.gyro = np.zeros((1, 3), dtype=np.float64)
            self.world_pos = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
            self.world_vel = np.zeros((1, 6), dtype=np.float64)
            self.rc_command = np.array([[1500, 1500, 1000, 1500, 1000, 1000]], dtype=np.uint16)
            self.motor_command = np.zeros((1, 4), dtype=np.float64)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _TimeoutBridge:
        step_count = 0

        def step(self, _fdm, _rc):
            raise TimeoutError("simulated timeout")

    view = _DummyView()
    ctx = SimpleNamespace(batch=lambda _b: view)
    rc_buf = np.full(16, 1500, dtype=np.uint16)
    ns = {
        "dataclass": dataclass,
        "np": np,
        "time": time,
        "el": el,
        "config": cfg,
        "initial_control": SemanticControl(angle_mode=False),
        "DelayedRcCommand": DelayedRcCommand,
        "SemanticControl": SemanticControl,
        "RcCommand": object,
        "semantic_to_rc": semantic_to_rc,
        "SensorDataBuffer": SensorDataBuffer,
        "ServoPacket": ServoPacket,
        "simulation_started": [False],
        "WITNESS_PATH": None,
        "REPLAY_PATH": None,
        "WARMUP_S": 2 * cfg.dt,
        "FAIL_FAST": True,
        "PURE_SCRIPTED": False,
        "exchange_batch": object(),
        "state": [None],
        "bridge": [_TimeoutBridge()],
        "sensor_buf": [SensorDataBuffer()],
        "start_time": [0.0],
        "_rc_channels_buffer": rc_buf,
        "_rc_channels_command": [None],
        "_rc_packet": RCPacket(timestamp=0.0, channels=rc_buf),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(EXAMPLE / "main.py"), "exec"), ns)

    # With warmup_responses > 0 and lockstep_steps == 0, FAIL_FAST must raise on tick 0.
    ns["state"][0] = ns["SITLState"](warmup_packets=2, warmup_responses=2, lockstep_steps=0)
    with pytest.raises(TimeoutError, match="simulated timeout"):
        ns["_sitl_pre_commit_exchange"](0, ctx)

    # With warmup_responses == 0 and lockstep_steps == 0, tick 0 timeout is tolerated (matches native).
    ns["state"][0] = ns["SITLState"](warmup_packets=0, warmup_responses=0, lockstep_steps=0)
    ns["_sitl_pre_commit_exchange"](0, ctx)
    assert ns["state"][0].lockstep_response is False
    assert ns["state"][0].motor_response is False
    assert ns["state"][0].lockstep_steps == 0
