#!/usr/bin/env python3
"""
Betaflight SITL Drone Simulation with Elodin

This is the main entry point for the Betaflight Software-In-The-Loop (SITL)
drone simulation integrating:
- Elodin physics simulation (rigid body dynamics, forces, sensors)
- Betaflight flight controller (running as SITL with GYROPID_SYNC)
- Lockstep time synchronization via pre_commit hooks (native Rust NativeStepHook
  off the Python GIL by default, with Python pre_commit and legacy post_step
  selectable via ELODIN_BF_BRIDGE)
- Optional BLAKE3 deterministic witnesses (el.DeterminismTrace) and offline
  hook replay (world.replay_pre_commit / elodin determinism replay-hook)
- s10 process orchestration for Betaflight lifecycle management

Usage:
    python3 examples/betaflight-sitl/hook/build.py  # Build native pre_commit hook
    elodin run examples/betaflight-sitl/main.py     # Headless with s10
    elodin editor examples/betaflight-sitl/main.py  # With 3D visualization
    python3 examples/betaflight-sitl/main.py run    # Direct Python execution

Prerequisites:
    1. Build Betaflight SITL with GYROPID_SYNC: ./build.sh
    2. Build the native pre_commit hook: python3 hook/build.py
    3. Initialize EEPROM (ARM/ANGLE): ./init_eeprom.py
"""

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import elodin as el
import jax.numpy as jnp
import numpy as np

from audit import AuditGuidance, AxisAudit
from baseline import C0Result, MIN_MOTOR_RESPONSE, evaluate_c0
from config import DEFAULT_CONFIG
from controls import (
    DelayedRcCommand,
    GuidanceMode,
    GuidanceUpdate,
    GatePose,
    RC_ANGLE,
    RC_ARMED,
    TruthGuidanceUpdate,
    TruthState,
    ManualGuidance,
    RcCommand,
    ScriptedGuidance,
    SemanticControl,
    semantic_to_rc,
)
from race_options import race_options_from_env
from exit_status import CallbackExecution, scenario_exit_code
from schematic import build_schematic
from referee import Referee, world_position_from_transform
from guidance import GuidancePhase, TruthGuidance, TruthGuidanceConfig
from guidance_cadence import GuidanceCadence, guidance_rate_from_env
from course_referee import CourseQualification, TruthCourseReferee
from hold_referee import (
    E_HOLD_RMS_LIMIT_M,
    E_HOLD_WINDOW_S,
    E_STANDOFF_DISTANCE_M,
    HoldEligibility,
    HoldQualification,
    StandoffHoldReferee,
)
from referee_audit import (
    RefereeAuditCollector,
    RefereeAuditResult,
    audit_initial_condition,
    evaluate_referee_audit,
    referee_audit_from_env,
)
from race_runtime import RaceTelemetry
from fpv_camera import (
    FAR,
    FOCAL_PX,
    FOV_DEG,
    FPS,
    HEIGHT,
    LATENCY_US,
    MOUNT,
    MSG,
    NEAR,
    TILT_DEG,
    WIDTH,
    sensor_rot_offset,
    FpvCamera,
)
from replay import RecordingFailed, ReplayRecorder
from sim import Drone, create_physics_system
from sensors import IMU, create_sensor_system, SensorDataBuffer
from comms import (
    BetaflightSyncBridge,
    FDMPacket,
    RCPacket,
    ServoPacket,
    MAX_RC_CHANNELS,
)


# --- Configuration ---
config = DEFAULT_CONFIG

try:
    race_options = race_options_from_env()
    guidance_mode = race_options.guidance
    race_course = race_options.course
    CAMERA_ENABLED = race_options.camera_enabled
    RECORD_DIR = race_options.record_dir
    truth_course_requested = (
        guidance_mode is GuidanceMode.TRUTH and race_course.name == "c1_straight"
    )
    guidance_cadence = GuidanceCadence(
        config.pid_rate,
        guidance_rate_from_env(
            guidance_mode.value, config.pid_rate, default_hz=100 if truth_course_requested else None
        ),
    )
    truth_guidance_config = TruthGuidanceConfig.for_course(race_course.name)
    if guidance_mode is GuidanceMode.TRUTH:
        config.simulation_time = truth_guidance_config.simulation_duration_s
except ValueError as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    sys.exit(2)

audit_value = os.environ.get("RACE_MANUAL_AUDIT", "0")
if audit_value not in ("0", "1"):
    print("ERROR: RACE_MANUAL_AUDIT must be '0' or '1'", file=sys.stderr)
    sys.exit(2)
audit_requested = audit_value == "1"
if audit_requested and guidance_mode is not GuidanceMode.MANUAL:
    print("ERROR: RACE_MANUAL_AUDIT=1 requires RACE_GUIDANCE=manual", file=sys.stderr)
    sys.exit(2)
try:
    referee_audit_config = referee_audit_from_env(
        os.environ,
        course_name=race_course.name,
        guidance_mode=guidance_mode.value,
        manual_audit_requested=audit_requested,
    )
except ValueError as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    sys.exit(2)
referee_audit_requested = referee_audit_config.enabled
if audit_requested:
    config.simulation_time = 24.0
if referee_audit_requested:
    initial_position, initial_velocity, simulation_time = audit_initial_condition(
        True,
        config.initial_position,
        config.initial_velocity,
        config.simulation_time,
    )
    config.initial_position = np.array(initial_position)
    config.initial_velocity = np.array(initial_velocity)
    config.simulation_time = simulation_time

_sim_time_override = os.environ.get("ELODIN_BF_SIM_TIME_S", "").strip()
if _sim_time_override:
    try:
        parsed_sim_time = float(_sim_time_override)
        if not np.isfinite(parsed_sim_time) or parsed_sim_time <= 0.0:
            raise ValueError("must be positive and finite")
        config.simulation_time = parsed_sim_time
    except ValueError as exc:
        print(f"ERROR: invalid ELODIN_BF_SIM_TIME_S={_sim_time_override!r}: {exc}", file=sys.stderr)
        sys.exit(2)

config.set_as_global()

# --- Bridge & Witness Options ---
ROOT = Path(__file__).resolve().parent
HOOK_LIBRARY = Path(
    os.environ.get(
        "ELODIN_BF_HOOK_LIB",
        str(
            ROOT
            / "hook/build/release"
            / (
                "libbetaflight_sitl_hook.dylib"
                if sys.platform == "darwin"
                else "libbetaflight_sitl_hook.so"
            )
        ),
    )
).resolve()

_bridge_raw = os.environ.get("ELODIN_BF_BRIDGE", "auto").strip().lower()
_BRIDGE_ALIASES = {
    "auto": "auto",
    "native": "pre-commit-native",
    "pre-commit-native": "pre-commit-native",
    "python": "pre-commit-python",
    "pre-commit-python": "pre-commit-python",
    "pre-commit": "auto",
    "post-step": "post-step",
    "post_step": "post-step",
}
if _bridge_raw not in _BRIDGE_ALIASES:
    print(
        f"ERROR: unknown ELODIN_BF_BRIDGE={_bridge_raw!r}; expected auto, pre-commit-native, "
        "pre-commit-python, or post-step",
        file=sys.stderr,
    )
    sys.exit(2)

BRIDGE_MODE = _BRIDGE_ALIASES[_bridge_raw]
if BRIDGE_MODE == "auto":
    BRIDGE_MODE = "pre-commit-native" if HOOK_LIBRARY.is_file() else "pre-commit-python"
if BRIDGE_MODE == "pre-commit-native" and not HOOK_LIBRARY.is_file():
    print(
        f"ERROR: native hook library missing at {HOOK_LIBRARY}; "
        "build it with: python3 examples/betaflight-sitl/hook/build.py",
        file=sys.stderr,
    )
    sys.exit(1)

REAL_TIME = os.environ.get("ELODIN_BF_REALTIME", "1").strip() != "0"
FAIL_FAST = os.environ.get("ELODIN_BF_FAIL_FAST", "1").strip() != "0"
WITNESS_PATH = os.environ.get("ELODIN_BF_WITNESS_PATH", "").strip() or None
WITNESS_RAW = os.environ.get("ELODIN_BF_WITNESS_RAW", "0").strip()
WITNESS_REFERENCE = os.environ.get("ELODIN_BF_WITNESS_REFERENCE", "").strip() or None
REPLAY_PATH = os.environ.get("ELODIN_BF_REPLAY", "").strip() or None
REPLAY_RESULT_PATH = os.environ.get("ELODIN_BF_REPLAY_RESULT_JSON", "").strip() or None
START_TIMESTAMP_ENV = os.environ.get("ELODIN_BF_START_TIMESTAMP", "").strip()
START_TIMESTAMP = int(START_TIMESTAMP_ENV) if START_TIMESTAMP_ENV else (0 if WITNESS_PATH else None)
BOOT_WAIT_MS = int(os.environ.get("ELODIN_BF_BOOT_WAIT_MS", "2000"))
WARMUP_S = float(os.environ.get("ELODIN_BF_WARMUP_S", "0.5"))
BRIDGE_TIMEOUT_MS = int(os.environ.get("ELODIN_BF_TIMEOUT_MS", "100"))
STATE_PORT = int(os.environ.get("ELODIN_BF_STATE_PORT", "9003"))
RC_PORT = int(os.environ.get("ELODIN_BF_RC_PORT", "9004"))
PWM_PORT = int(os.environ.get("ELODIN_BF_PWM_PORT", "9002"))
BF_HOST = os.environ.get("ELODIN_BF_HOST", "127.0.0.1")

if guidance_mode is GuidanceMode.SCRIPTED:
    command_source = ScriptedGuidance()
    initial_control = SemanticControl(angle_mode=False)
elif audit_requested:
    command_source = AuditGuidance()
    initial_control = SemanticControl.safe()
elif guidance_mode is GuidanceMode.TRUTH:
    command_source = TruthGuidance(truth_guidance_config)
    initial_control = SemanticControl.safe()
else:
    command_source = ManualGuidance()
    initial_control = SemanticControl.safe()

# Pure scripted runs without courses, camera, recording, or audits can run the
# 8 kHz hot path completely inside a single pre_commit exchange hook (zero Python
# calls per tick when BRIDGE_MODE == "pre-commit-native").
PURE_SCRIPTED = (
    guidance_mode is GuidanceMode.SCRIPTED
    and race_course.name == "none"
    and not CAMERA_ENABLED
    and RECORD_DIR is None
    and not audit_requested
    and not referee_audit_requested
)


# --- Betaflight Binary Path ---
BETAFLIGHT_PATH = Path(
    os.environ.get(
        "ELODIN_BF_BIN",
        str(ROOT / "betaflight" / "obj" / "main" / "betaflight_SITL.elf"),
    )
)

if not REPLAY_PATH and not BETAFLIGHT_PATH.exists():
    print(f"ERROR: Betaflight SITL not found at {BETAFLIGHT_PATH}")
    print("Run ./build.sh in examples/betaflight-sitl to build it")
    sys.exit(1)


# --- Clean up stale processes from previous runs ---
def cleanup_stale_betaflight():
    """Kill any stale Betaflight SITL processes from previous runs."""
    try:
        subprocess.run(["pkill", "-f", "betaflight_SITL"], capture_output=True, timeout=5)
        time.sleep(0.1)
    except Exception:
        pass


if "--no-s10" not in sys.argv and not REPLAY_PATH and os.environ.get("ELODIN_BF_NO_CLEANUP") != "1":
    cleanup_stale_betaflight()


# --- World Creation ---
world = el.World()

initial_rc_array = semantic_to_rc(initial_control).as_array()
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
        Drone(rc_command=jnp.array(initial_rc_array, dtype=jnp.uint16)),
        IMU(),
        RaceTelemetry(),
    ],
    name="drone",
)

truth_gate_poses = (
    tuple(
        GatePose(
            index=int(gate.index),
            center_enu=tuple(float(value) for value in gate.center),
            yaw_rad=float(gate.yaw),
            inner_size_m=float(gate.inner_size),
        )
        for gate in race_course.gates
    )
    if guidance_mode is GuidanceMode.TRUTH
    else ()
)

# Opt-in FPV camera. Registering a sensor_camera starts the render server.
if CAMERA_ENABLED:
    world.sensor_camera(
        entity=drone,
        name="fpv",
        width=WIDTH,
        height=HEIGHT,
        fov=FOV_DEG,
        near=NEAR,
        far=FAR,
        pos_offset=MOUNT,
        rot_offset=sensor_rot_offset(),
        format="rgba",
        fps=FPS,
    )

world.schematic(
    build_schematic(
        race_course,
        audit_enabled=referee_audit_requested,
        camera_enabled=CAMERA_ENABLED,
    ),
    "betaflight-sitl.kdl",
)


# --- System ---
physics = create_physics_system(config)
sensors = create_sensor_system(config)
system = physics | sensors


# --- Prepared Handles for pre_commit & Deterministic Witnesses ---
exchange_batch = world.prepare_batch(
    {
        "accel": world.prepare_component("accel", [drone]),
        "gyro": world.prepare_component("gyro", [drone]),
        "world_pos": world.prepare_component("world_pos", [drone]),
        "world_vel": world.prepare_component("world_vel", [drone]),
        "rc_command": world.prepare_component("rc_command", [drone], access="write"),
        "motor_command": world.prepare_component("motor_command", [drone], access="write"),
    }
)

mission_batch = None
debug_batch = None
fpv_history = None
if not PURE_SCRIPTED or BRIDGE_MODE == "pre-commit-python":
    mission_batch = world.prepare_batch(
        {
            "baro": world.prepare_component("baro", [drone]),
            "mag": world.prepare_component("mag", [drone]),
            "manual_control": world.prepare_component("manual_control", [drone]),
            "guidance_mode": world.prepare_component("guidance_mode", [drone], access="write"),
            "last_gate_passed": world.prepare_component(
                "last_gate_passed", [drone], access="write"
            ),
            "gate_pass_times": world.prepare_component("gate_pass_times", [drone], access="write"),
        }
    )
    debug_batch = world.prepare_batch(
        {
            "motor_thrust": world.prepare_component("motor_thrust", [drone]),
            "body_thrust": world.prepare_component("body_thrust", [drone]),
            "force": world.prepare_component("force", [drone]),
        }
    )

# Only prepare message history when camera is enabled so non-camera runs keep
# Elodin's background write-behind DB commits off the 8 kHz simulation thread.
if CAMERA_ENABLED and BRIDGE_MODE != "post-step":
    fpv_history = world.prepare_message_history(MSG)

witness_plan = None
if WITNESS_PATH or REPLAY_PATH:
    witness_plan = world.prepare_witness(
        {"exchange": exchange_batch},
        channels={
            "betaflight.fdm": (exchange_batch, FDMPacket.SIZE),
            "betaflight.rc": (exchange_batch, RCPacket.SIZE),
            "betaflight.motors": (exchange_batch, 4 * 8),
        },
        external={"betaflight.servo_reply": (exchange_batch, ServoPacket.SIZE)},
        stages=(
            ["after_systems", "after_hook:0", "after_commit"]
            if PURE_SCRIPTED or CAMERA_ENABLED
            else None
        ),
    )


# --- Betaflight Process Management via s10 ---
if not REPLAY_PATH:
    betaflight_recipe = el.s10.PyRecipe.process(
        name="Betaflight SITL",
        cmd=str(BETAFLIGHT_PATH),
        cwd=str(ROOT),
    )
    world.recipe(betaflight_recipe)

if guidance_mode is GuidanceMode.MANUAL and not audit_requested and not REPLAY_PATH:
    controller_path = ROOT / "controller"
    stick_mode = os.environ.get("RACE_STICK_MODE", "2")
    if stick_mode not in ("1", "2"):
        raise ValueError("RACE_STICK_MODE must be '1' or '2'")
    controller_args = ["--mode1"] if stick_mode == "1" else []
    controller_host = os.environ.get("RACE_CONTROLLER_HOST")
    if controller_host:
        controller_args.extend(["--host", controller_host])
    if not controller_args:
        controller_args = None
    controller_binary = os.environ.get("RACE_CONTROLLER_BIN")
    if controller_binary:
        binary = Path(controller_binary).resolve()
        if not binary.is_file():
            raise RuntimeError(f"manual controller binary not found: {binary}")
        manual_controller_recipe = el.s10.PyRecipe.process(
            name="Betaflight manual controller",
            cmd=str(binary),
            args=controller_args,
            ready=el.s10.Ready.delay(100),
            ready_timeout="120s",
        )
    else:
        manual_controller_recipe = el.s10.PyRecipe.cargo(
            name="Betaflight manual controller",
            path=str(controller_path),
            args=controller_args,
            ready=el.s10.Ready.delay(100),
            ready_timeout="120s",
        )
    world.recipe(manual_controller_recipe)

print(f"Betaflight SITL: {BETAFLIGHT_PATH.name}")
print(f"Bridge style: {BRIDGE_MODE} (realtime={REAL_TIME})")
print(f"Guidance: {'audit (simulation time)' if audit_requested else guidance_mode.value}")
if guidance_mode is GuidanceMode.TRUTH:
    print(f"Truth guidance cadence: {float(guidance_cadence.hz):g}Hz (simulation ticks)")
if referee_audit_requested:
    print(
        "Referee audit: controlled ballistic fixture "
        f"position={tuple(config.initial_position)} velocity={tuple(config.initial_velocity)}"
    )
if race_course.gates:
    print(
        f"Race course: {race_course.name} "
        f"({len(race_course.gates)} gate, inner opening {race_course.inner_size:.1f}m)"
    )
print(f"Simulation: {config.simulation_time}s at {config.pid_rate:.0f}Hz PID loop")
print(
    f"Requested sensor rates: gyro={config.gyro_rate:.0f}Hz, accel={config.accel_rate:.0f}Hz, "
    f"baro={config.baro_rate:.0f}Hz, mag={config.mag_rate:.0f}Hz"
)
if CAMERA_ENABLED:
    print(
        f"FPV camera: {MSG} {WIDTH}x{HEIGHT} @ {FPS:.0f}Hz "
        f"fov={FOV_DEG:.2f}° latency={LATENCY_US}us (RACE_CAMERA=1)"
    )
else:
    print("FPV camera: disabled (RACE_CAMERA=0)")


# --- SITL State ---
@dataclass
class SITLState:
    """State for SITL synchronization."""

    tick: int = 0
    sim_time: float = 0.0
    warmup_packets: int = 0
    warmup_responses: int = 0
    motors: np.ndarray = None
    rc_latch: DelayedRcCommand | None = None
    selected_control: SemanticControl | None = None
    rc_telemetry: RcCommand | None = None
    barometer: float | None = None
    magnetometer: np.ndarray | None = None
    manual_values: np.ndarray | None = None
    phase: str = "boot"
    max_motor: float = 0.0
    lockstep_steps: int = 0
    lockstep_response: bool = False
    motor_response: bool = False
    guidance_phase_code: int = 0
    last_gate_passed: int = -1
    max_altitude: float = float(config.initial_position[2])

    def __post_init__(self):
        if self.motors is None:
            self.motors = np.zeros(4)
        if self.rc_latch is None:
            self.rc_latch = DelayedRcCommand(semantic_to_rc(initial_control))
        if self.selected_control is None:
            self.selected_control = initial_control


MAX_TICKS = int(config.simulation_time / config.dt)
callback_execution = CallbackExecution(MAX_TICKS) if truth_course_requested else None
simulation_started = [False]

bridge = [None]
sensor_buf = [None]
state = [None]
start_time = [None]
last_print = [0.0]
c0_result: list[C0Result | None] = [None]
axis_audit = AxisAudit() if audit_requested else None
referee = Referee(race_course)
referee.observe_truth(config.initial_position, 0.0)
race_result_emitted = [False]
race_result_line_count = [0]
referee_audit_result: list[RefereeAuditResult | None] = [None]
referee_audit_result_emitted = [False]
truth_hold_referee = (
    StandoffHoldReferee(
        race_course.gates[0],
        standoff_distance_m=E_STANDOFF_DISTANCE_M,
        duration_s=E_HOLD_WINDOW_S,
        threshold_m=E_HOLD_RMS_LIMIT_M,
        max_sample_gap_s=config.dt * 1.5,
    )
    if guidance_mode is GuidanceMode.TRUTH and race_course.name == "single"
    else None
)
truth_course_referee = (
    TruthCourseReferee(max_sample_gap_s=config.dt * 1.5) if truth_course_requested else None
)
truth_course_result: list[CourseQualification | None] = [None]
truth_course_result_emitted = [False]
truth_hold_result: list[HoldQualification | None] = [None]
truth_hold_result_emitted = [False]
referee_audit_collector = (
    RefereeAuditCollector(tuple(float(value) for value in config.initial_position))
    if referee_audit_requested
    else None
)
fpv = FpvCamera() if CAMERA_ENABLED else None
fpv_report = [None]
recorder_box: list[ReplayRecorder | None] = [None]
recording_failed = [False]
run_receipt: list[dict | None] = [None]


def _recorder() -> ReplayRecorder | None:
    """Create the replay writer on the first recorded tick, not at import."""

    if RECORD_DIR is None:
        return None
    if recorder_box[0] is None:
        recorder_box[0] = ReplayRecorder(
            RECORD_DIR,
            simulation_rate_hz=config.pid_rate,
            block_ticks=16,
            frame_shape=(HEIGHT, WIDTH, 4),
            intrinsics={
                "fx": FOCAL_PX,
                "fy": FOCAL_PX,
                "cx": WIDTH / 2.0,
                "cy": HEIGHT / 2.0,
                "width": WIDTH,
                "height": HEIGHT,
            },
            mount_position_body=MOUNT,
            tilt_deg=TILT_DEG,
            inner_size_m=race_course.inner_size,
            gates=tuple(
                (gate.index, gate.center, gate.yaw, gate.inner_size) for gate in race_course.gates
            ),
        )
    return recorder_box[0]


def finish_recording() -> None:
    recorder = recorder_box[0]
    if recorder is None:
        return
    try:
        recorder.finish()
    except RecordingFailed as error:
        recording_failed[0] = True
        cause = error.__cause__ if isinstance(error.__cause__, BaseException) else error
        print(
            f"[RACE_RECORD] FAILED path={error.directory} "
            f"error={type(cause).__name__}: {cause} (bundle incomplete; rerun)"
        )


def emit_race_result() -> None:
    """Emit the enabled course's final result exactly once."""

    if race_course.gates and not race_result_emitted[0]:
        print(referee.result().format())
        race_result_emitted[0] = True
        race_result_line_count[0] += 1


def emit_final_results() -> None:
    """Emit the race and qualification contracts once, in that order."""

    emit_race_result()
    if referee_audit_requested and not referee_audit_result_emitted[0]:
        assert referee_audit_collector is not None
        evidence = referee_audit_collector.evidence(
            race_result=referee.result(),
            race_line_count=race_result_line_count[0],
            audit_line_count=1,
        )
        result = evaluate_referee_audit(evidence)
        referee_audit_result[0] = result
        print(result.format())
        if not result.passed:
            print(f"Referee audit failed checks: {','.join(result.failed_checks)}")
        referee_audit_result_emitted[0] = True
    if truth_hold_referee is not None and not truth_hold_result_emitted[0]:
        result = truth_hold_referee.result()
        truth_hold_result[0] = result
        print(result.format())
        truth_hold_result_emitted[0] = True
    if truth_course_referee is not None and not truth_course_result_emitted[0]:
        result = truth_course_referee.result(
            referee.result(), adapter_failure_reason=callback_execution.failure_reason
        )
        truth_course_result[0] = result
        print(result.format())
        print(
            f"[F-GUIDANCE] phase={command_source.phase.name} "
            f"reason={command_source.failure_reason or 'none'}"
        )
        truth_course_result_emitted[0] = True


# Pre-allocated buffers to avoid allocation in hot loop
_rc_channels_buffer = np.full(MAX_RC_CHANNELS, 1500, dtype=np.uint16)
_rc_packet = RCPacket(timestamp=0.0, channels=_rc_channels_buffer)
_rc_channels_command: list[RcCommand | None] = [None]
_zero_sensor_vector = np.zeros(3)
_component_reads = [
    "drone.accel",
    "drone.gyro",
    "drone.world_pos",
    "drone.world_vel",
]
_manual_input_tick_interval = max(1, round(config.pid_rate / 1_000.0))
_barometer_tick_interval = config.baro_tick_interval
_magnetometer_tick_interval = config.mag_tick_interval


def _ensure_python_bridge_initialized() -> None:
    if bridge[0] is not None:
        return
    print("[SITL] Initializing bridge...")
    bridge[0] = BetaflightSyncBridge(
        host=BF_HOST,
        state_port=STATE_PORT,
        rc_port=RC_PORT,
        pwm_port=PWM_PORT,
        timeout_ms=BRIDGE_TIMEOUT_MS,
    )
    sensor_buf[0] = SensorDataBuffer()
    state[0] = SITLState()
    bridge[0].start()
    print("[SITL] Waiting for Betaflight to initialize...")
    if BOOT_WAIT_MS > 0:
        time.sleep(BOOT_WAIT_MS / 1000.0)

    print("[SITL] Sending warmup packets...")
    warmup_buf = SensorDataBuffer()
    warmup_fdm = warmup_buf.build_fdm()
    warmup_channels = np.full(MAX_RC_CHANNELS, 1500, dtype=np.uint16)
    semantic_to_rc(initial_control).fill_channels(warmup_channels)
    warmup_rc = RCPacket(timestamp=0.0, channels=warmup_channels)

    warmup_count = 0
    consecutive_timeouts = 0
    warmup_packets = int(WARMUP_S / config.dt)
    state[0].warmup_packets = warmup_packets
    for i in range(warmup_packets):
        try:
            warmup_fdm.timestamp = i * config.dt
            warmup_rc.timestamp = i * config.dt
            bridge[0].step(warmup_fdm, warmup_rc)
            warmup_count += 1
            consecutive_timeouts = 0
        except TimeoutError:
            consecutive_timeouts += 1
            if FAIL_FAST and consecutive_timeouts >= 25:
                bridge[0].stop()
                bridge[0] = None
                state[0] = None
                raise TimeoutError(
                    f"Betaflight SITL did not respond during warmup after {consecutive_timeouts} timeouts"
                )
    state[0].warmup_responses = warmup_count
    print(f"[SITL] Warmup complete ({warmup_count} responses at {config.pid_rate:.0f}Hz)")
    print("[SITL] Bridge ready")


def _print_c0_summary(
    *,
    sim_time: float,
    elapsed: float,
    total_ticks: int,
    sync_steps: int,
    max_motor: float,
    max_altitude: float,
    final_z: float,
    final_vz: float,
    lockstep_steps: int,
) -> None:
    print()
    print("=" * 50)
    print("Simulation complete!")
    print(
        f"  Simulated: {sim_time:.1f}s in {elapsed:.1f}s "
        f"({sim_time / elapsed if elapsed > 0 else 0:.1f}x realtime)"
    )
    print(f"  Total ticks: {total_ticks}")
    print(f"  Sync steps: {sync_steps}")
    print(f"  Max motor: {max_motor:.3f}")
    print(f"  Final position: z={final_z:.2f}m, vz={final_vz:.2f}m/s")
    print()

    result = evaluate_c0(
        lockstep_steps=lockstep_steps,
        max_motor=max_motor,
        initial_altitude=float(config.initial_position[2]),
        max_altitude=max_altitude,
    )
    c0_result[0] = result
    if result.passed:
        print("SUCCESS: SITL integration working! Drone took off!")
    elif lockstep_steps <= 0:
        print("WARNING: No lockstep motor responses received from Betaflight.")
    elif result.motor_response:
        print("WARNING: Motors responded but drone did not take off.")
        print("  Check physics pipeline: motor_command -> thrust -> force")
    elif max_motor > 0.02:
        print("WARNING: Motors armed but no throttle response.")
    else:
        print("WARNING: No motor response. Check Betaflight configuration.")
    print(result.format())


_native_status_cache: list = [None, None]
_native_tick_out = ctypes.c_uint64(0)
_native_ok_out = ctypes.c_uint32(0)
_native_steps_out = ctypes.c_uint64(0)
_native_timeouts_out = ctypes.c_uint64(0)


def _read_native_step_status(expected_tick: int) -> tuple[bool, int]:
    """Read `(lockstep_response, lockstep_steps)` published by `betaflight_step`."""
    fn = _native_status_cache[1]
    if fn is None:
        lib = ctypes.CDLL(str(HOOK_LIBRARY))
        fn = lib.betaflight_last_step_status
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int
        _native_status_cache[0] = lib
        _native_status_cache[1] = fn
    has_step = fn(
        ctypes.byref(_native_tick_out),
        ctypes.byref(_native_ok_out),
        ctypes.byref(_native_steps_out),
        ctypes.byref(_native_timeouts_out),
    )
    if not has_step:
        return False, 0
    steps = int(_native_steps_out.value)
    if _native_tick_out.value != expected_tick:
        return False, steps
    return bool(_native_ok_out.value), steps


# --- pre_commit Hooks (Default Path) ---


def _sitl_pre_commit_exchange(tick: int, ctx: el.WorldStepContext) -> None:
    """Python pre_commit exchange hook matching the native hook's wire and witness layout."""
    simulation_started[0] = True
    witness_active = WITNESS_PATH is not None or REPLAY_PATH is not None
    replay_bytes = ctx.witness_replay("betaflight.servo_reply") if REPLAY_PATH else None
    replaying = replay_bytes is not None

    if state[0] is None:
        if replaying:
            sensor_buf[0] = SensorDataBuffer()
            state[0] = SITLState(warmup_packets=int(WARMUP_S / config.dt))
        else:
            _ensure_python_bridge_initialized()
    if start_time[0] is None:
        start_time[0] = time.time()

    s = state[0]
    b = bridge[0]
    buf = sensor_buf[0]
    s.tick = tick
    s.sim_time = tick * config.dt
    packet_time = (s.warmup_packets + tick) * config.dt

    with ctx.batch(exchange_batch) as view:
        accel = view.accel[0]
        gyro = view.gyro[0]
        world_pos = view.world_pos[0]
        world_vel = view.world_vel[0]
        rc6 = view.rc_command[0]

        s.max_altitude = max(s.max_altitude, float(world_pos[6]))
        buf.update(
            world_pos=world_pos,
            world_vel=world_vel,
            accel=accel,
            gyro=gyro,
            timestamp=packet_time,
            copy=False,
        )
        fdm = buf.build_fdm()

        if _rc_channels_command[0] is None or not np.array_equal(_rc_channels_buffer[:6], rc6):
            _rc_channels_buffer.fill(1500)
            _rc_channels_buffer[:6] = rc6
            _rc_channels_command[0] = tuple(int(v) for v in rc6)
        _rc_packet.timestamp = packet_time

        if witness_active:
            fdm_bytes = fdm.pack()
            rc_bytes = _rc_packet.pack()
            ctx.witness_bytes(
                "betaflight.fdm", np.frombuffer(fdm_bytes, dtype=np.uint8).reshape(1, -1)
            )
            ctx.witness_bytes(
                "betaflight.rc", np.frombuffer(rc_bytes, dtype=np.uint8).reshape(1, -1)
            )

        s.lockstep_response = False
        s.motor_response = False
        if replaying:
            raw_reply = bytes(replay_bytes[0])
            s.motors = ServoPacket.from_bytes(raw_reply).motor_speed.astype(np.float64, copy=False)
            s.lockstep_response = True
            s.lockstep_steps += 1
            s.motor_response = bool(s.motors.shape == (4,) and np.all(np.isfinite(s.motors)))
        else:
            try:
                steps_before = b.step_count
                s.motors = b.step(fdm, _rc_packet).astype(np.float64, copy=False)
                s.lockstep_response = b.step_count > steps_before
                if s.lockstep_response:
                    s.lockstep_steps += 1
                    s.motor_response = bool(
                        s.motors.shape == (4,) and np.all(np.isfinite(s.motors))
                    )
                if witness_active:
                    raw_reply = ServoPacket(motor_speed=s.motors.astype(np.float32)).pack()
                    ctx.witness_bytes(
                        "betaflight.servo_reply",
                        np.frombuffer(raw_reply, dtype=np.uint8).reshape(1, -1),
                    )
            except TimeoutError:
                if FAIL_FAST and (s.lockstep_steps > 0 or s.warmup_responses > 0):
                    raise

        s.max_motor = max(s.max_motor, float(np.max(s.motors)))
        view.motor_command[0] = s.motors
        if witness_active:
            ctx.witness_bytes(
                "betaflight.motors",
                np.asarray(s.motors, dtype="<f8").view(np.uint8).reshape(1, -1),
            )

        if PURE_SCRIPTED:
            t_sim = s.sim_time
            if t_sim < command_source.boot_grace:
                command_source.phase = "boot"
                next_control = SemanticControl(angle_mode=False)
            elif t_sim < command_source.boot_grace + command_source.arm_duration:
                command_source.phase = "arm"
                next_control = SemanticControl(armed=True, angle_mode=False)
            elif (
                t_sim
                < command_source.boot_grace
                + command_source.arm_duration
                + command_source.throttle_duration
            ):
                command_source.phase = "throttle"
                next_control = SemanticControl(
                    throttle=command_source.flight_throttle, armed=True, angle_mode=False
                )
            else:
                command_source.phase = "disarm"
                next_control = SemanticControl(angle_mode=False)
            s.phase = command_source.phase
            if next_control != s.selected_control:
                s.selected_control = next_control
                s.rc_latch.retain_for_next_tick(semantic_to_rc(next_control))
            view.rc_command[0] = s.rc_latch.command_for_exchange().as_array()
            if tick >= MAX_TICKS - 1:
                if b is not None:
                    b.stop()
                ctx.stop_recipes()
                _print_c0_summary(
                    sim_time=s.sim_time,
                    elapsed=time.time() - start_time[0],
                    total_ticks=s.tick,
                    sync_steps=b.step_count if b is not None else s.lockstep_steps,
                    max_motor=s.max_motor,
                    max_altitude=s.max_altitude,
                    final_z=float(world_pos[6]),
                    final_vz=float(world_vel[5]),
                    lockstep_steps=s.lockstep_steps,
                )


def _sitl_pre_commit_mission(tick: int, ctx: el.WorldStepContext) -> None:
    """Guidance, camera history, referee, and telemetry hook running after Hook 0."""
    simulation_started[0] = True
    if state[0] is None:
        state[0] = SITLState(warmup_packets=int(WARMUP_S / config.dt))
    if start_time[0] is None:
        start_time[0] = time.time()

    s = state[0]
    s.tick = tick
    s.sim_time = tick * config.dt
    t = s.sim_time

    barometer_fresh = tick % _barometer_tick_interval == 0
    magnetometer_fresh = tick % _magnetometer_tick_interval == 0
    manual_input_poll = isinstance(command_source, ManualGuidance) and (
        tick % _manual_input_tick_interval == 0
    )
    audit_telemetry_poll = (
        referee_audit_collector is not None and referee_audit_collector.telemetry_due(tick)
    )

    with ctx.batch(exchange_batch) as ex_view, ctx.batch(mission_batch) as m_view:
        accel = ex_view.accel[0]
        gyro = ex_view.gyro[0]
        world_pos = ex_view.world_pos[0]
        world_vel = ex_view.world_vel[0]
        motors = ex_view.motor_command[0]
        rc_sent_arr = ex_view.rc_command[0]

        s.motors = motors.copy()
        s.max_motor = max(s.max_motor, float(np.max(s.motors)))
        s.max_altitude = max(s.max_altitude, float(world_pos[6]))
        if BRIDGE_MODE == "pre-commit-native":
            lockstep_ok, native_steps = _read_native_step_status(tick)
            s.lockstep_response = lockstep_ok
            s.lockstep_steps = native_steps
            s.motor_response = bool(
                lockstep_ok and motors.shape == (4,) and np.all(np.isfinite(motors))
            )

        command_sent = RcCommand(
            roll=int(rc_sent_arr[0]),
            pitch=int(rc_sent_arr[1]),
            throttle=int(rc_sent_arr[2]),
            yaw=int(rc_sent_arr[3]),
            arm=int(rc_sent_arr[4]),
            mode=int(rc_sent_arr[5]),
        )
        if axis_audit is not None:
            axis_audit.observe(command_sent, gyro, s.motors)

        current_truth_position = world_position_from_transform(world_pos)
        if referee_audit_collector is not None:
            referee_audit_collector.record_truth_read(current_truth_position)
        if audit_telemetry_poll:
            assert referee_audit_collector is not None
            referee_audit_collector.record_telemetry(
                int(m_view.last_gate_passed[0][0]),
                tuple(float(v) for v in m_view.gate_pass_times[0]),
            )

        if barometer_fresh:
            s.barometer = float(m_view.baro[0][0])
        if magnetometer_fresh:
            s.magnetometer = m_view.mag[0].copy()
        if manual_input_poll:
            s.manual_values = m_view.manual_control[0].copy()

        frame = None
        frame_time = None
        frame_fresh = False
        if fpv is not None and fpv_history is not None:
            sample = fpv.poll(
                lambda _name, ts: ctx.read_at(fpv_history, ts, "at_or_before"),
                ctx.timestamp,
                t,
            )
            frame = sample.frame
            frame_time = sample.frame_time
            frame_fresh = sample.fresh

        recorder = _recorder()
        if recorder is not None:
            recorder.observe(
                tick=tick,
                sim_time=t,
                gyro=gyro,
                accel=accel,
                world_pos=world_pos,
                world_vel=world_vel,
                barometer=s.barometer,
                barometer_fresh=barometer_fresh,
                magnetometer=s.magnetometer,
                magnetometer_fresh=magnetometer_fresh,
                frame=frame,
                frame_time=frame_time,
                frame_fresh=frame_fresh,
            )

        scheduled = guidance_cadence.due(tick) if guidance_mode is GuidanceMode.TRUTH else True
        forced = (
            guidance_mode is GuidanceMode.TRUTH
            and not guidance_cadence.full_rate
            and command_source.fast_update_required(
                world_pos,
                world_vel,
                gyro,
                last_gate_passed=s.last_gate_passed,
            )
        )
        next_control = s.selected_control
        if scheduled or forced:
            if forced and not scheduled:
                guidance_cadence.forced_updates += 1
            progress = referee.progress()
            update_values = {
                "sim_time": t,
                "tick": tick,
                "gyro": gyro,
                "accel": accel,
                "barometer": s.barometer,
                "barometer_fresh": barometer_fresh,
                "magnetometer": s.magnetometer,
                "magnetometer_fresh": magnetometer_fresh,
                "frame": frame,
                "frame_time": frame_time,
                "frame_fresh": frame_fresh,
                "last_gate_passed": progress.last_gate_passed,
                "next_gate_index": progress.next_gate_index,
                "gate_count": progress.gate_count,
                "gate_inner_size": progress.gate_inner_size,
            }
            if guidance_mode is GuidanceMode.TRUTH:
                try:
                    truth_state = TruthState(
                        position_enu=tuple(float(v) for v in world_pos[4:7]),
                        velocity_enu=tuple(float(v) for v in world_vel[3:6]),
                        orientation_xyzw=tuple(float(v) for v in world_pos[:4]),
                    )
                except (TypeError, ValueError, IndexError):
                    truth_state = None
                truth_update = TruthGuidanceUpdate(
                    **update_values,
                    truth_state=truth_state,
                    gate_poses=truth_gate_poses,
                )
                next_control = command_source.update(truth_update)
                s.phase = command_source.phase.name.lower()
                phase_code = command_source.phase_code
                if phase_code != s.guidance_phase_code:
                    print(
                        f"[GUIDANCE] t={t:.6f} phase={command_source.phase.name} "
                        f"next_gate={progress.next_gate_index} "
                        f"reason={command_source.failure_reason or 'none'}"
                    )
                    m_view.guidance_mode[0][0] = phase_code
                    s.guidance_phase_code = phase_code
            else:
                update = GuidanceUpdate(**update_values)
                if isinstance(command_source, (ScriptedGuidance, AuditGuidance)):
                    next_control = command_source.update(update)
                    s.phase = command_source.phase
                else:
                    command_source.accept_input(s.manual_values, time.monotonic())
                    next_control = command_source.update(update)
                    s.phase = "manual" if command_source.fresh else "failsafe"

        if next_control != s.selected_control:
            s.selected_control = next_control
            s.rc_latch.retain_for_next_tick(semantic_to_rc(next_control))
        next_command = s.rc_latch.command_for_exchange()
        if next_command != s.rc_telemetry:
            ex_view.rc_command[0] = next_command.as_array()
            s.rc_telemetry = next_command

        gate_event = None
        if race_course.gates and current_truth_position is not None:
            gate_event = referee.observe_truth(current_truth_position, t)
            if referee_audit_collector is not None:
                referee_audit_collector.record_scoring_tick(
                    current_truth_position, tick, gate_event
                )
            if gate_event is not None:
                s.last_gate_passed = gate_event.gate_index
                m_view.last_gate_passed[0][0] = gate_event.gate_index
                m_view.gate_pass_times[0] = np.array(
                    referee.telemetry_pass_times(), dtype=np.float64
                )

        if truth_hold_referee is not None:
            truth_hold_referee.observe_truth(
                current_truth_position,
                t,
                HoldEligibility(
                    phase_hold=command_source.phase is GuidancePhase.HOLD,
                    armed=command_sent.arm >= RC_ARMED,
                    angle_mode=command_sent.mode >= RC_ANGLE,
                    lockstep_response=s.lockstep_response,
                    motor_response=(
                        s.motor_response and float(np.max(s.motors)) > MIN_MOTOR_RESPONSE
                    ),
                ),
                gate_crossed=gate_event is not None,
                phase_fault=command_source.phase is GuidancePhase.FAULT,
            )

        if truth_course_referee is not None:
            truth_course_referee.observe_truth(
                t,
                world_pos,
                world_vel,
                command_sent,
                s.motors,
                lockstep_response=s.lockstep_response and s.motor_response,
                race_complete=referee.progress().next_gate_index is None,
                guidance_fault=command_source.phase is GuidancePhase.FAULT,
            )

        if t - last_print[0] >= 1.0:
            armed = "ARMED" if np.any(s.motors > 0.02) else "DISARMED"
            elapsed = time.time() - start_time[0]
            rate = t / elapsed if elapsed > 0 else 0.0
            pos_str = f"z={float(world_pos[6]):+.2f}m vz={float(world_vel[5]):+.2f}m/s"
            with ctx.batch(debug_batch) as d_view:
                mt = d_view.motor_thrust[0]
                bt = d_view.body_thrust[0]
                frc = d_view.force[0]
                q = world_pos[:4]
                debug_str = (
                    f"\n    [DEBUG] motor_cmd={float(s.motors.sum()):.3f} thrust={float(mt.sum()):.2f}N"
                    f"\n    [DEBUG] body_thrust=[{bt[3]:.1f},{bt[4]:.1f},{bt[5]:.1f}]N (linear xyz)"
                    f"\n    [DEBUG] force=[{frc[3]:.1f},{frc[4]:.1f},{frc[5]:.1f}]N (linear xyz)"
                    f"\n    [DEBUG] quat(xyzw)=[{q[0]:.3f},{q[1]:.3f},{q[2]:.3f},{q[3]:.3f}]"
                )
            print(
                f"  t={t:5.1f}s | {s.phase:8} | {armed:8} | "
                f"motors=[{s.motors[0]:.3f},{s.motors[1]:.3f},{s.motors[2]:.3f},{s.motors[3]:.3f}] | "
                f"{pos_str} | {rate:.1f}x realtime{debug_str}"
            )
            last_print[0] = t

        if tick >= MAX_TICKS - 1:
            if bridge[0] is not None:
                bridge[0].stop()
            ctx.stop_recipes()
            elapsed = time.time() - start_time[0]
            final_z = float(world_pos[6])
            final_vz = float(world_vel[5])
            s.max_altitude = max(s.max_altitude, final_z)
            print()
            print("=" * 50)
            print("Simulation complete!")
            print(
                f"  Simulated: {s.sim_time:.1f}s in {elapsed:.1f}s "
                f"({s.sim_time / elapsed if elapsed > 0 else 0:.1f}x realtime)"
            )
            print(f"  Total ticks: {s.tick}")
            print(
                f"  Sync steps: {bridge[0].step_count if bridge[0] is not None else s.lockstep_steps}"
            )
            if guidance_mode is GuidanceMode.TRUTH:
                updates = guidance_cadence.scheduled_updates + guidance_cadence.forced_updates
                duration = (tick + 1) * config.dt
                print(
                    f"[GUIDANCE_RATE] hz={float(guidance_cadence.hz):g} "
                    f"scheduled={guidance_cadence.scheduled_updates} "
                    f"forced={guidance_cadence.forced_updates} updates={updates} "
                    f"ticks={tick + 1} duration_s={duration:.6f} "
                    f"effective_hz={updates / duration:.6f}"
                )
            print(f"  Max motor: {s.max_motor:.3f}")
            print(f"  Final position: z={final_z:.2f}m, vz={final_vz:.2f}m/s")
            print()
            if fpv is not None and fpv_history is not None:
                fpv_report[0] = fpv.finish(
                    lambda _name, ts: ctx.read_at(fpv_history, ts, "at_or_before"),
                    ctx.timestamp,
                )
                print(fpv_report[0].format())
                print()
            if guidance_mode is GuidanceMode.SCRIPTED and not referee_audit_requested:
                result = evaluate_c0(
                    lockstep_steps=s.lockstep_steps,
                    max_motor=s.max_motor,
                    initial_altitude=float(config.initial_position[2]),
                    max_altitude=s.max_altitude,
                )
                c0_result[0] = result
                print(result.format())
            elif isinstance(command_source, ManualGuidance):
                print(
                    f"Manual input ended in {command_source.reason!r}; vehicle commanded disarmed on exit."
                )
            if axis_audit is not None:
                print(axis_audit.format())


def sitl_pre_commit_mission(tick: int, ctx: el.WorldStepContext) -> None:
    """Track normal completion and fatal callback evidence in pre_commit mission runs."""
    simulation_started[0] = True
    try:
        if callback_execution is not None:
            callback_execution.begin(tick)
        _sitl_pre_commit_mission(tick, ctx)
        if callback_execution is not None:
            callback_execution.completed(tick)
        if tick >= MAX_TICKS - 1:
            emit_final_results()
    except BaseException as error:
        if callback_execution is not None:
            callback_execution.record_error(error)
        raise


# --- Legacy post_step Callback (ELODIN_BF_BRIDGE=post-step) ---


def _sitl_post_step(tick: int, ctx: el.StepContext):
    """
    Post-step callback for lockstep SITL synchronization.

    The ordering is intentional: sensors and the command retained on tick N-1
    are exchanged first; only after the motor response does the selected source
    compute and retain the command that will be sent on tick N+1.
    """
    if bridge[0] is None:
        print("[SITL] Initializing bridge...")
        bridge[0] = BetaflightSyncBridge(timeout_ms=100)
        sensor_buf[0] = SensorDataBuffer()
        state[0] = SITLState()
        bridge[0].start()
        print("[SITL] Waiting for Betaflight to initialize...")
        time.sleep(2)

        print("[SITL] Sending warmup packets...")
        warmup_buf = SensorDataBuffer()
        warmup_fdm = warmup_buf.build_fdm()
        warmup_channels = np.full(MAX_RC_CHANNELS, 1500, dtype=np.uint16)
        semantic_to_rc(initial_control).fill_channels(warmup_channels)
        warmup_rc = RCPacket(timestamp=0.0, channels=warmup_channels)

        warmup_count = 0
        warmup_packets = int(0.5 / config.dt)
        state[0].warmup_packets = warmup_packets
        for i in range(warmup_packets):
            try:
                warmup_fdm.timestamp = i * config.dt
                warmup_rc.timestamp = i * config.dt
                bridge[0].step(warmup_fdm, warmup_rc)
                warmup_count += 1
            except TimeoutError:
                pass
        state[0].warmup_responses = warmup_count
        print(f"[SITL] Warmup complete ({warmup_count} responses at {config.pid_rate:.0f}Hz)")
        print("[SITL] Bridge ready")

    if start_time[0] is None:
        start_time[0] = time.time()

    s = state[0]
    b = bridge[0]
    buf = sensor_buf[0]

    s.tick = tick
    s.sim_time = tick * config.dt
    t = s.sim_time
    packet_time = (s.warmup_packets + tick) * config.dt

    accel = _zero_sensor_vector
    gyro = _zero_sensor_vector
    barometer = s.barometer
    magnetometer = s.magnetometer
    manual_values = s.manual_values
    current_truth_position = None
    world_pos = None
    world_vel = None
    barometer_fresh = tick % _barometer_tick_interval == 0
    magnetometer_fresh = tick % _magnetometer_tick_interval == 0
    manual_input_poll = isinstance(command_source, ManualGuidance) and (
        tick % _manual_input_tick_interval == 0
    )
    reads = _component_reads.copy()
    if barometer_fresh:
        reads.append("drone.baro")
    if magnetometer_fresh:
        reads.append("drone.mag")
    if manual_input_poll:
        reads.append("drone.manual_control")
    audit_telemetry_poll = (
        referee_audit_collector is not None and referee_audit_collector.telemetry_due(tick)
    )
    if audit_telemetry_poll:
        reads.extend(["drone.last_gate_passed", "drone.gate_pass_times"])
    sensor_read_succeeded = False
    try:
        sensor_data = ctx.component_batch_operation(reads=reads)
        accel = sensor_data["drone.accel"]
        gyro = sensor_data["drone.gyro"]
        world_pos = sensor_data["drone.world_pos"]
        world_vel = sensor_data["drone.world_vel"]
        current_truth_position = world_position_from_transform(world_pos)
        if referee_audit_collector is not None:
            referee_audit_collector.record_truth_read(current_truth_position)
        if audit_telemetry_poll:
            assert referee_audit_collector is not None
            referee_audit_collector.record_telemetry(
                int(sensor_data["drone.last_gate_passed"][0]),
                tuple(float(value) for value in sensor_data["drone.gate_pass_times"]),
            )
        if barometer_fresh:
            s.barometer = float(sensor_data["drone.baro"][0])
            barometer = s.barometer
        if magnetometer_fresh:
            s.magnetometer = sensor_data["drone.mag"]
            magnetometer = s.magnetometer
        if manual_input_poll:
            s.manual_values = sensor_data["drone.manual_control"]
            manual_values = s.manual_values
        sensor_read_succeeded = True
        s.max_altitude = max(s.max_altitude, float(world_pos[6]))

        buf.update(
            world_pos=world_pos,
            world_vel=world_vel,
            accel=accel,
            gyro=gyro,
            timestamp=packet_time,
            copy=False,
        )
    except (RuntimeError, TypeError, ValueError, IndexError) as e:
        if tick > 5:
            print(f"[SITL] Warning: Could not read sensor data: {e}")
        buf.timestamp = packet_time

    command_sent = s.rc_latch.command_for_exchange()
    if command_sent != _rc_channels_command[0]:
        command_sent.fill_channels(_rc_channels_buffer)
        _rc_channels_command[0] = command_sent
    fdm = buf.build_fdm()
    _rc_packet.timestamp = packet_time

    s.lockstep_response = False
    s.motor_response = False
    try:
        steps_before = b.step_count
        s.motors = b.step(fdm, _rc_packet)
        s.lockstep_response = b.step_count > steps_before
        if s.lockstep_response:
            s.lockstep_steps += 1
            motor_values = np.asarray(s.motors)
            s.motor_response = bool(
                motor_values.shape == (4,) and np.all(np.isfinite(motor_values))
            )
        s.max_motor = max(s.max_motor, float(np.max(s.motors)))
        ctx.write_component("drone.motor_command", s.motors)
        if axis_audit is not None:
            axis_audit.observe(command_sent, gyro, s.motors)
    except TimeoutError:
        pass

    frame = None
    frame_time = None
    frame_fresh = False
    if fpv is not None:
        sample = fpv.poll(ctx.read_msg_at, ctx.timestamp, t)
        frame = sample.frame
        frame_time = sample.frame_time
        frame_fresh = sample.fresh
    if sensor_read_succeeded and world_pos is not None and world_vel is not None:
        recorder = _recorder()
        if recorder is not None:
            recorder.observe(
                tick=tick,
                sim_time=t,
                gyro=gyro,
                accel=accel,
                world_pos=world_pos,
                world_vel=world_vel,
                barometer=barometer,
                barometer_fresh=barometer_fresh,
                magnetometer=magnetometer,
                magnetometer_fresh=magnetometer_fresh,
                frame=frame,
                frame_time=frame_time,
                frame_fresh=frame_fresh,
            )

    scheduled = guidance_cadence.due(tick) if guidance_mode is GuidanceMode.TRUTH else True
    forced = (
        guidance_mode is GuidanceMode.TRUTH
        and not guidance_cadence.full_rate
        and command_source.fast_update_required(
            world_pos if sensor_read_succeeded else None,
            world_vel if sensor_read_succeeded else None,
            gyro,
            last_gate_passed=s.last_gate_passed,
        )
    )
    next_control = s.selected_control
    if scheduled or forced:
        if forced and not scheduled:
            guidance_cadence.forced_updates += 1
        progress = referee.progress()
        update_values = {
            "sim_time": t,
            "tick": tick,
            "gyro": gyro,
            "accel": accel,
            "barometer": barometer,
            "barometer_fresh": barometer_fresh and sensor_read_succeeded,
            "magnetometer": magnetometer,
            "magnetometer_fresh": magnetometer_fresh and sensor_read_succeeded,
            "frame": frame,
            "frame_time": frame_time,
            "frame_fresh": frame_fresh,
            "last_gate_passed": progress.last_gate_passed,
            "next_gate_index": progress.next_gate_index,
            "gate_count": progress.gate_count,
            "gate_inner_size": progress.gate_inner_size,
        }
        if guidance_mode is GuidanceMode.TRUTH:
            truth_state = None
            if sensor_read_succeeded and world_pos is not None and world_vel is not None:
                try:
                    truth_state = TruthState(
                        position_enu=tuple(float(value) for value in world_pos[4:7]),
                        velocity_enu=tuple(float(value) for value in world_vel[3:6]),
                        orientation_xyzw=tuple(float(value) for value in world_pos[:4]),
                    )
                except (TypeError, ValueError, IndexError):
                    truth_state = None
            truth_update = TruthGuidanceUpdate(
                **update_values,
                truth_state=truth_state,
                gate_poses=truth_gate_poses,
            )
            next_control = command_source.update(truth_update)
            s.phase = command_source.phase.name.lower()
            phase_code = command_source.phase_code
            if phase_code != s.guidance_phase_code:
                print(
                    f"[GUIDANCE] t={t:.6f} phase={command_source.phase.name} "
                    f"next_gate={progress.next_gate_index} "
                    f"reason={command_source.failure_reason or 'none'}"
                )
                ctx.write_component("drone.guidance_mode", np.array([phase_code], dtype=np.int64))
                s.guidance_phase_code = phase_code
        else:
            update = GuidanceUpdate(**update_values)
            if isinstance(command_source, (ScriptedGuidance, AuditGuidance)):
                next_control = command_source.update(update)
                s.phase = command_source.phase
            else:
                command_source.accept_input(manual_values, time.monotonic())
                next_control = command_source.update(update)
                s.phase = "manual" if command_source.fresh else "failsafe"

    if next_control != s.selected_control:
        s.selected_control = next_control
        s.rc_latch.retain_for_next_tick(semantic_to_rc(next_control))
    next_command = s.rc_latch.command_for_exchange()
    if next_command != s.rc_telemetry:
        ctx.write_component("drone.rc_command", next_command.as_array())
        s.rc_telemetry = next_command

    gate_event = None
    if race_course.gates and current_truth_position is not None:
        gate_event = referee.observe_truth(current_truth_position, t)
        if referee_audit_collector is not None:
            referee_audit_collector.record_scoring_tick(current_truth_position, tick, gate_event)
        if gate_event is not None:
            s.last_gate_passed = gate_event.gate_index
            ctx.component_batch_operation(
                writes={
                    "drone.last_gate_passed": np.array([gate_event.gate_index], dtype=np.int64),
                    "drone.gate_pass_times": np.array(
                        referee.telemetry_pass_times(), dtype=np.float64
                    ),
                }
            )

    if truth_hold_referee is not None:
        truth_hold_referee.observe_truth(
            current_truth_position,
            t,
            HoldEligibility(
                phase_hold=command_source.phase is GuidancePhase.HOLD,
                armed=command_sent.arm >= RC_ARMED,
                angle_mode=command_sent.mode >= RC_ANGLE,
                lockstep_response=s.lockstep_response,
                motor_response=(s.motor_response and float(np.max(s.motors)) > MIN_MOTOR_RESPONSE),
            ),
            gate_crossed=gate_event is not None,
            phase_fault=command_source.phase is GuidancePhase.FAULT,
        )

    if truth_course_referee is not None:
        truth_course_referee.observe_truth(
            t,
            world_pos if sensor_read_succeeded else None,
            world_vel if sensor_read_succeeded else None,
            command_sent,
            s.motors,
            lockstep_response=s.lockstep_response and s.motor_response,
            race_complete=referee.progress().next_gate_index is None,
            guidance_fault=command_source.phase is GuidancePhase.FAULT,
        )

    if t - last_print[0] >= 1.0:
        armed = "ARMED" if np.any(s.motors > 0.02) else "DISARMED"
        elapsed = time.time() - start_time[0]
        rate = t / elapsed if elapsed > 0 else 0
        try:
            pos = np.array(ctx.read_component("drone.world_pos"))
            z_pos = pos[6] if len(pos) > 6 else pos[2]
            vel = np.array(ctx.read_component("drone.world_vel"))
            z_vel = vel[5] if len(vel) > 5 else vel[2]
            pos_str = f"z={z_pos:+.2f}m vz={z_vel:+.2f}m/s"
        except Exception:
            pos_str = "z=?.??m"

        try:
            motor_cmd_db = np.array(ctx.read_component("drone.motor_command"))
            motor_thrust = np.array(ctx.read_component("drone.motor_thrust"))
            body_thrust = np.array(ctx.read_component("drone.body_thrust"))
            force = np.array(ctx.read_component("drone.force"))
            world_pos = np.array(ctx.read_component("drone.world_pos"))
            quat_xyzw = world_pos[:4]
            debug_str = (
                f"\n    [DEBUG] motor_cmd={motor_cmd_db.sum():.3f} thrust={motor_thrust.sum():.2f}N"
                f"\n    [DEBUG] body_thrust=[{body_thrust[3]:.1f},{body_thrust[4]:.1f},{body_thrust[5]:.1f}]N (linear xyz)"
                f"\n    [DEBUG] force=[{force[3]:.1f},{force[4]:.1f},{force[5]:.1f}]N (linear xyz)"
                f"\n    [DEBUG] quat(xyzw)=[{quat_xyzw[0]:.3f},{quat_xyzw[1]:.3f},{quat_xyzw[2]:.3f},{quat_xyzw[3]:.3f}]"
            )
        except Exception as e:
            debug_str = f"\n    [DEBUG] read failed: {e}"

        print(
            f"  t={t:5.1f}s | {s.phase:8} | {armed:8} | "
            f"motors=[{s.motors[0]:.3f},{s.motors[1]:.3f},{s.motors[2]:.3f},{s.motors[3]:.3f}] | "
            f"{pos_str} | {rate:.1f}x realtime{debug_str}"
        )
        last_print[0] = t

    if tick >= MAX_TICKS - 1:
        b.stop()
        ctx.stop_recipes()
        elapsed = time.time() - start_time[0]

        try:
            final_pos = np.array(ctx.read_component("drone.world_pos"))
            final_z = final_pos[6] if len(final_pos) > 6 else final_pos[2]
            s.max_altitude = max(s.max_altitude, float(final_z))
            final_vel = np.array(ctx.read_component("drone.world_vel"))
            final_vz = final_vel[5] if len(final_vel) > 5 else final_vel[2]
        except Exception:
            final_z = 0.0
            final_vz = 0.0

        print()
        print("=" * 50)
        print("Simulation complete!")
        print(
            f"  Simulated: {s.sim_time:.1f}s in {elapsed:.1f}s "
            f"({s.sim_time / elapsed if elapsed > 0 else 0:.1f}x realtime)"
        )
        print(f"  Total ticks: {s.tick}")
        print(f"  Sync steps: {b.step_count}")
        if guidance_mode is GuidanceMode.TRUTH:
            updates = guidance_cadence.scheduled_updates + guidance_cadence.forced_updates
            duration = (tick + 1) * config.dt
            print(
                f"[GUIDANCE_RATE] hz={float(guidance_cadence.hz):g} "
                f"scheduled={guidance_cadence.scheduled_updates} "
                f"forced={guidance_cadence.forced_updates} updates={updates} "
                f"ticks={tick + 1} duration_s={duration:.6f} "
                f"effective_hz={updates / duration:.6f}"
            )
        print(f"  Max motor: {s.max_motor:.3f}")
        print(f"  Final position: z={final_z:.2f}m, vz={final_vz:.2f}m/s")
        print()

        if fpv is not None:
            fpv_report[0] = fpv.finish(ctx.read_msg_at, ctx.timestamp)
            print(fpv_report[0].format())
            print()

        if guidance_mode is GuidanceMode.SCRIPTED and not referee_audit_requested:
            result = evaluate_c0(
                lockstep_steps=s.lockstep_steps,
                max_motor=s.max_motor,
                initial_altitude=float(config.initial_position[2]),
                max_altitude=s.max_altitude,
            )
            c0_result[0] = result
            if result.passed:
                print("SUCCESS: SITL integration working! Drone took off!")
            elif s.lockstep_steps <= 0:
                print("WARNING: No lockstep motor responses received from Betaflight.")
            elif result.motor_response:
                print("WARNING: Motors responded but drone did not take off.")
                print("  Check physics pipeline: motor_command -> thrust -> force")
            elif s.max_motor > 0.02:
                print("WARNING: Motors armed but no throttle response.")
            else:
                print("WARNING: No motor response. Check Betaflight configuration.")
            print(result.format())
        elif isinstance(command_source, ManualGuidance):
            print(
                f"Manual input ended in {command_source.reason!r}; vehicle commanded disarmed on exit."
            )

        if axis_audit is not None:
            print(axis_audit.format())


def sitl_post_step(tick: int, ctx: el.StepContext):
    """Keep fatal F callback evidence before the SDK can log/swallow PyErr.

    Mark normal completion only after every callback and final cleanup succeeds.
    Other scenarios retain their existing grading and shutdown behavior.
    """
    simulation_started[0] = True
    try:
        if callback_execution is not None:
            callback_execution.begin(tick)
        _sitl_post_step(tick, ctx)
        if callback_execution is not None:
            callback_execution.completed(tick)
        if tick >= MAX_TICKS - 1:
            emit_final_results()
    except BaseException as error:
        if callback_execution is not None:
            callback_execution.record_error(error)
        raise


def next_filename(pattern: str) -> str:
    match = re.search(r"(X+)$", pattern)
    if not match:
        return pattern

    width = len(match.group(1))
    prefix = pattern[:-width]

    i = 0
    while True:
        fname = f"{prefix}{i:0{width}d}"
        if not os.path.exists(fname):
            return fname
        i += 1


def _witness_raw(value: str) -> bool | tuple[int, int]:
    if ":" in value:
        start, stop = value.split(":", 1)
        return int(start), int(stop)
    return value == "1"


def _build_pre_commit_hooks(native_stats_path: Path | None) -> list:
    if BRIDGE_MODE == "pre-commit-native":
        os.environ["ELODIN_BF_DT_S"] = f"{config.dt:.17g}"
        os.environ["ELODIN_BF_WARMUP_S"] = f"{WARMUP_S:.17g}"
        os.environ["ELODIN_BF_BOOT_WAIT_MS"] = str(BOOT_WAIT_MS)
        os.environ["ELODIN_BF_TIMEOUT_MS"] = str(BRIDGE_TIMEOUT_MS)
        os.environ["ELODIN_BF_FAIL_FAST"] = "1" if FAIL_FAST else "0"
        os.environ["ELODIN_BF_SCRIPTED_NATIVE"] = "1" if PURE_SCRIPTED else "0"
        os.environ["ELODIN_BF_INITIAL_ANGLE"] = "1" if initial_control.angle_mode else "0"
        if isinstance(command_source, ScriptedGuidance):
            os.environ["ELODIN_BF_BOOT_GRACE_S"] = f"{command_source.boot_grace:.17g}"
            os.environ["ELODIN_BF_ARM_DURATION_S"] = f"{command_source.arm_duration:.17g}"
            os.environ["ELODIN_BF_THROTTLE_DURATION_S"] = f"{command_source.throttle_duration:.17g}"
            os.environ["ELODIN_BF_FLIGHT_THROTTLE"] = f"{command_source.flight_throttle:.17g}"
        if native_stats_path is not None:
            os.environ["ELODIN_BF_STATS_JSON"] = str(native_stats_path)
        exchange_hook = el.NativeStepHook.load(
            str(HOOK_LIBRARY),
            input=exchange_batch,
            symbol="betaflight_step",
            workers=1,
        )
    else:
        exchange_hook = _sitl_pre_commit_exchange

    if PURE_SCRIPTED:
        return [exchange_hook]
    return [exchange_hook, sitl_pre_commit_mission]


# --- Offline Witness Replay Mode ---
if REPLAY_PATH:
    replay_hooks = _build_pre_commit_hooks(None)
    replay_result = world.replay_pre_commit(REPLAY_PATH, replay_hooks)
    if REPLAY_RESULT_PATH:
        out = Path(REPLAY_RESULT_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(replay_result, indent=2) + "\n", encoding="utf-8")
    mismatch = replay_result["first_mismatch"]
    print(
        el.determinism.describe(mismatch)
        if mismatch
        else f"reproduced {replay_result['ticks']} ticks ({replay_result['bytes']} bytes)"
    )
    sys.exit(1 if mismatch else 0)


# --- Run Simulation ---
_db_override = os.environ.get("ELODIN_BF_DB_PATH", "").strip()
if _db_override:
    db_filename = _db_override
    if Path(db_filename).exists():
        shutil.rmtree(db_filename) if Path(db_filename).is_dir() else Path(db_filename).unlink()
else:
    db_filename = next_filename("betaflight_dbXXX")

_native_stats_tmp: Path | None = None
_pre_commit_hooks = None
if BRIDGE_MODE != "post-step":
    if BRIDGE_MODE == "pre-commit-native" and PURE_SCRIPTED:
        fd, tmp_name = tempfile.mkstemp(prefix="bf_native_stats_", suffix=".json")
        os.close(fd)
        Path(tmp_name).unlink(missing_ok=True)
        _native_stats_tmp = Path(tmp_name)
    _pre_commit_hooks = _build_pre_commit_hooks(_native_stats_tmp)

_determinism_trace = (
    el.DeterminismTrace(
        WITNESS_PATH,
        witness_plan,
        raw=_witness_raw(WITNESS_RAW),
        reference=WITNESS_REFERENCE,
    )
    if WITNESS_PATH and witness_plan is not None
    else None
)

_run_wall_start = time.time()


def _on_receipt(receipt: dict) -> None:
    run_receipt[0] = receipt
    if receipt.get("cycles", 0) > 0 or receipt.get("failed_hook") is not None:
        simulation_started[0] = True


try:
    if BRIDGE_MODE == "post-step":
        world.run(
            system,
            simulation_rate=config.pid_rate,
            generate_real_time=REAL_TIME,
            max_ticks=config.total_sim_ticks,
            post_step=sitl_post_step,
            db_path=db_filename,
            interactive=False,
            start_timestamp=START_TIMESTAMP,
            on_receipt=_on_receipt,
        )
    else:
        world.run(
            system,
            simulation_rate=config.pid_rate,
            generate_real_time=REAL_TIME,
            max_ticks=config.total_sim_ticks,
            pre_commit=_pre_commit_hooks,
            db_path=db_filename,
            interactive=False,
            start_timestamp=START_TIMESTAMP,
            determinism_trace=_determinism_trace,
            on_receipt=_on_receipt,
        )
finally:
    if _native_stats_tmp is not None and _native_stats_tmp.is_file():
        try:
            native_stats = json.loads(_native_stats_tmp.read_text(encoding="utf-8"))
            rows = native_stats.get("rows") or []
            if rows:
                row0 = rows[0]
                if row0.get("lockstep_steps", 0) > 0 or row0.get("last_tick", 0) > 0:
                    simulation_started[0] = True
                if c0_result[0] is None and PURE_SCRIPTED:
                    sim_wall = float(row0.get("sim_wall_s") or 0.0)
                    _print_c0_summary(
                        sim_time=(row0["last_tick"] + 1) * config.dt,
                        elapsed=sim_wall
                        if sim_wall > 0.0
                        else max(time.time() - _run_wall_start, 1e-6),
                        total_ticks=int(row0["last_tick"]),
                        sync_steps=int(row0["warmup_responses"]) + int(row0["lockstep_steps"]),
                        max_motor=float(row0["max_motor"]),
                        max_altitude=float(row0["max_altitude"]),
                        final_z=float(row0["final_z"]),
                        final_vz=float(row0["final_vz"]),
                        lockstep_steps=int(row0["lockstep_steps"]),
                    )
        finally:
            _native_stats_tmp.unlink(missing_ok=True)
    if simulation_started[0]:
        emit_final_results()
        finish_recording()

print(f"Wrote database to: {db_filename}")

if not simulation_started[0]:
    print("\nNo simulation ticks executed.")
    print("Usage: python3 examples/betaflight-sitl/main.py run")
else:
    exit_code = scenario_exit_code(
        execution_exit_code=callback_execution.exit_code
        if callback_execution is not None
        else None,
        course_exit_code=truth_course_result[0].exit_code if truth_course_result[0] else None,
        hold_exit_code=truth_hold_result[0].exit_code if truth_hold_result[0] else None,
        c0_passed=c0_result[0].passed if c0_result[0] else None,
        referee_exit_code=referee_audit_result[0].exit_code if referee_audit_result[0] else None,
        axis_passed=axis_audit.passed if axis_audit is not None else None,
        camera_accepted=fpv_report[0].accepted if fpv_report[0] is not None else None,
        recording_failed=recording_failed[0] if RECORD_DIR is not None else None,
    )
    if exit_code:
        sys.exit(exit_code)
