#!/usr/bin/env python3
"""
Betaflight SITL Drone Simulation with Elodin

This is the main entry point for the Betaflight Software-In-The-Loop (SITL)
drone simulation integrating:
- Elodin physics simulation (rigid body dynamics, forces, sensors)
- Betaflight flight controller (running as SITL with GYROPID_SYNC)
- Lockstep time synchronization via post_step callback
- s10 process orchestration for Betaflight lifecycle management

Usage:
    python3 examples/betaflight-sitl/main.py run    # Headless simulation
    elodin run examples/betaflight-sitl/main.py     # Headless with s10
    elodin editor examples/betaflight-sitl/main.py  # With 3D visualization

Prerequisites:
    1. Build Betaflight SITL with GYROPID_SYNC: ./build.sh
    2. (Optional) Configure Betaflight via CLI: socat + screen
"""

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import elodin as el
import jax.numpy as jnp
import numpy as np
from audit import AuditGuidance, AxisAudit
from baseline import MIN_MOTOR_RESPONSE, C0Result, evaluate_c0
from comms import (
    MAX_RC_CHANNELS,
    BetaflightSyncBridge,
    RCPacket,
)
from config import DEFAULT_CONFIG
from controls import (
    RC_ANGLE,
    RC_ARMED,
    DelayedRcCommand,
    GatePose,
    GuidanceMode,
    GuidanceUpdate,
    ManualGuidance,
    RcCommand,
    ScriptedGuidance,
    SemanticControl,
    TruthGuidanceUpdate,
    TruthState,
    semantic_to_rc,
)
from course_referee import CourseQualification, TruthCourseReferee
from exit_status import CallbackExecution, scenario_exit_code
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
    FpvCamera,
    sensor_rot_offset,
)
from guidance import GuidancePhase, TruthGuidance, TruthGuidanceConfig
from guidance_cadence import GuidanceCadence, guidance_rate_from_env
from hold_referee import (
    E_HOLD_RMS_LIMIT_M,
    E_HOLD_WINDOW_S,
    E_STANDOFF_DISTANCE_M,
    J_HOLD_RMS_LIMIT_M,
    J_HOLD_TRACKING_FRACTION,
    HoldEligibility,
    HoldQualification,
    StandoffHoldReferee,
)
from nav_runtime import NavTelemetry
from race_options import race_options_from_env
from race_runtime import RaceTelemetry
from referee import Referee, world_position_from_transform
from referee_audit import (
    RefereeAuditCollector,
    RefereeAuditResult,
    audit_initial_condition,
    evaluate_referee_audit,
    referee_audit_from_env,
)
from replay import RecordingFailed, ReplayRecorder
from schematic import build_schematic
from sensors import IMU, SensorDataBuffer, create_sensor_system
from shadow_referee import ShadowQualification, ShadowReferee
from sim import Drone, create_physics_system
from vision_guidance import VisionGuidance, VisionPipeline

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
    if guidance_mode is GuidanceMode.TRUTH or guidance_mode is GuidanceMode.VISION:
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
config.set_as_global()

if guidance_mode is GuidanceMode.SCRIPTED:
    command_source = ScriptedGuidance()
    initial_control = SemanticControl(angle_mode=False)
elif audit_requested:
    command_source = AuditGuidance()
    initial_control = SemanticControl.safe()
elif guidance_mode is GuidanceMode.TRUTH:
    command_source = TruthGuidance(truth_guidance_config)
    initial_control = SemanticControl.safe()
elif guidance_mode is GuidanceMode.VISION:
    command_source = VisionGuidance(truth_guidance_config)
    initial_control = SemanticControl.safe()
else:
    command_source = ManualGuidance()
    initial_control = SemanticControl.safe()


# --- Betaflight Binary Path ---
BETAFLIGHT_PATH = Path(__file__).parent / "betaflight" / "obj" / "main" / "betaflight_SITL.elf"

if not BETAFLIGHT_PATH.exists():
    print(f"ERROR: Betaflight SITL not found at {BETAFLIGHT_PATH}")
    print("Run ./build.sh in examples/betaflight-sitl to build it")
    sys.exit(1)


# --- Clean up stale processes from previous runs ---
# This runs BEFORE s10 starts, so it only affects leftover processes from
# previous interrupted simulations, not the current run's Betaflight.
def cleanup_stale_betaflight():
    """Kill any stale Betaflight SITL processes from previous runs."""
    try:
        subprocess.run(["pkill", "-f", "betaflight_SITL"], capture_output=True, timeout=5)
        time.sleep(0.1)  # Brief pause to let the process terminate
    except Exception:
        pass


# Only cleanup when running with s10 (without --no-s10 flag)
# s10 will start a fresh Betaflight after world.run() begins
if "--no-s10" not in sys.argv:
    cleanup_stale_betaflight()


# --- World Creation ---
world = el.World()

drone_parts = [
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
    Drone(),
    IMU(),
    RaceTelemetry(),
]
if race_options.shadow or guidance_mode is GuidanceMode.VISION:
    drone_parts.append(NavTelemetry())
drone = world.spawn(drone_parts, name="drone")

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

# Editor schematic for visualization. Procedural gate boxes use the editor's
# standard non-emissive material; their constant poses supply the gate yaw.
# The FPV pane, hidden drone mesh, and ground plane are injected only when enabled.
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


# --- Betaflight Process Management via s10 ---
# Register Betaflight SITL as an s10 process recipe
# s10 will manage the process lifecycle (start/stop) in all execution contexts
betaflight_recipe = el.s10.PyRecipe.process(
    name="Betaflight SITL",
    cmd=str(BETAFLIGHT_PATH),
    cwd=str(Path(__file__).parent),
)
world.recipe(betaflight_recipe)

# Manual input is deliberately a separate s10-supervised process. The default
# scripted example and simulation-time automated audit neither build nor start it.
if guidance_mode is GuidanceMode.MANUAL and not audit_requested:
    controller_path = Path(__file__).parent / "controller"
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
    f"Requested sensor rates: gyro={config.gyro_rate:.0f}Hz, accel={config.accel_rate:.0f}Hz, baro={config.baro_rate:.0f}Hz, mag={config.mag_rate:.0f}Hz"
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


# Calculate max ticks for completion detection
MAX_TICKS = int(config.simulation_time / config.dt)
callback_tracking = (
    truth_course_requested or guidance_mode is GuidanceMode.VISION or race_options.shadow
)
callback_execution = CallbackExecution(MAX_TICKS) if callback_tracking else None
simulation_started = [False]

# Shared state (using lists for mutable closure)
bridge = [None]
sensor_buf = [None]
state = [None]
start_time = [None]
last_print = [0.0]
c0_result: list[C0Result | None] = [None]
axis_audit = AxisAudit() if audit_requested else None
referee = Referee(race_course)
# Establish the pre-integration truth sample so even a first-tick segment has
# a well-defined previous endpoint.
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
vision_hold_referee = (
    StandoffHoldReferee(
        race_course.gates[0],
        standoff_distance_m=E_STANDOFF_DISTANCE_M,
        duration_s=E_HOLD_WINDOW_S,
        threshold_m=J_HOLD_RMS_LIMIT_M,
        max_sample_gap_s=config.dt * 1.5,
        min_tracking_fraction=J_HOLD_TRACKING_FRACTION,
        result_label="J-HOLD",
        guidance_input="GuidanceUpdate",
    )
    if guidance_mode is GuidanceMode.VISION
    else None
)
shadow_pipeline = VisionPipeline() if race_options.shadow else None
shadow_referee = (
    ShadowReferee({gate.index: tuple(gate.center) for gate in race_course.gates})
    if race_options.shadow
    else None
)
truth_course_referee = (
    TruthCourseReferee(max_sample_gap_s=config.dt * 1.5) if truth_course_requested else None
)
truth_course_result: list[CourseQualification | None] = [None]
truth_course_result_emitted = [False]
truth_hold_result: list[HoldQualification | None] = [None]
truth_hold_result_emitted = [False]
vision_hold_result: list[HoldQualification | None] = [None]
vision_hold_result_emitted = [False]
shadow_result: list[ShadowQualification | None] = [None]
shadow_result_emitted = [False]
referee_audit_collector = (
    RefereeAuditCollector(tuple(float(value) for value in config.initial_position))
    if referee_audit_requested
    else None
)
fpv = FpvCamera() if CAMERA_ENABLED else None
fpv_report = [None]
recorder_box: list[ReplayRecorder | None] = [None]
recording_failed = [False]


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


def _write_navigation(ctx, step) -> None:
    """Write the 50 Hz navigator batch and a fresh-frame detection, if either is due."""

    if step is None:
        return
    writes = {}
    if step.telemetry is not None:
        writes.update(step.telemetry)
        if step.gate_det is None:
            writes.pop("drone.gate_det", None)
    if step.gate_det is not None:
        writes["drone.gate_det"] = step.gate_det
    if writes:
        ctx.component_batch_operation(writes=writes)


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
            # This is the single line emitted immediately below.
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
    if vision_hold_referee is not None and not vision_hold_result_emitted[0]:
        result = vision_hold_referee.result()
        vision_hold_result[0] = result
        print(result.format())
        vision_hold_result_emitted[0] = True
    if shadow_referee is not None and not shadow_result_emitted[0]:
        result = shadow_referee.result()
        shadow_result[0] = result
        print(result.format())
        if shadow_pipeline is not None:
            print(
                f"[J-SHADOW-COST] mean_step_us={shadow_pipeline.mean_step_us:.1f} "
                f"max_step_us={shadow_pipeline.max_step_us:.1f}"
            )
        shadow_result_emitted[0] = True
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
# Manual packets arrive at about 100 Hz. Sampling the DB seam at 1 kHz keeps
# control latency below 1 ms while avoiding an unnecessary array conversion on
# every 125 microsecond physics tick. Freshness is still checked every tick.
_manual_input_tick_interval = max(1, round(config.pid_rate / 1_000.0))
_barometer_tick_interval = config.baro_tick_interval
_magnetometer_tick_interval = config.mag_tick_interval


def _sitl_post_step(tick: int, ctx: el.StepContext):
    """
    Post-step callback for lockstep SITL synchronization.

    The ordering is intentional: sensors and the command retained on tick N-1
    are exchanged first; only after the motor response does the selected source
    compute and retain the command that will be sent on tick N+1.
    """
    # Lazy initialization - only start bridge when first tick runs
    if bridge[0] is None:
        print("[SITL] Initializing bridge...")
        bridge[0] = BetaflightSyncBridge(timeout_ms=100)
        sensor_buf[0] = SensorDataBuffer()
        state[0] = SITLState()
        bridge[0].start()
        # Give Betaflight (started by s10) time to fully initialize
        # Betaflight needs time to complete gyro calibration and internal setup
        print("[SITL] Waiting for Betaflight to initialize...")
        time.sleep(2)

        # Warmup phase: Send some initial packets to prime Betaflight's RC processing
        # This helps stabilize the throttle response on fresh starts
        print("[SITL] Sending warmup packets...")
        warmup_buf = SensorDataBuffer()
        warmup_fdm = warmup_buf.build_fdm()
        warmup_channels = np.full(MAX_RC_CHANNELS, 1500, dtype=np.uint16)
        semantic_to_rc(initial_control).fill_channels(warmup_channels)
        warmup_rc = RCPacket(timestamp=0.0, channels=warmup_channels)

        warmup_count = 0
        warmup_packets = int(0.5 / config.dt)  # 500ms of warmup at PID rate
        state[0].warmup_packets = warmup_packets
        for i in range(warmup_packets):
            try:
                warmup_fdm.timestamp = i * config.dt
                warmup_rc.timestamp = i * config.dt
                bridge[0].step(warmup_fdm, warmup_rc)
                warmup_count += 1
            except TimeoutError:
                pass  # Expected during initial warmup
        print(f"[SITL] Warmup complete ({warmup_count} responses at {config.pid_rate:.0f}Hz)")
        print("[SITL] Bridge ready")

    if start_time[0] is None:
        start_time[0] = time.time()

    s = state[0]
    b = bridge[0]
    buf = sensor_buf[0]

    # Update timing
    s.tick = tick
    s.sim_time = tick * config.dt
    t = s.sim_time
    # The firmware rejects FDM packets older than the last warmup packet.
    packet_time = (s.warmup_packets + tick) * config.dt

    # Read current state and due lower-rate samples in one DB transaction.
    # component_batch_operation already returns fresh NumPy arrays, so the
    # callback can transfer them to its short-lived FDM buffer without first
    # making another copy.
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

        # The batch operation returned new owned arrays. The FDM buffer keeps
        # those arrays only until they are replaced on the next tick, so another
        # copy here would just consume the 125 microsecond lockstep budget.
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
        if guidance_mode is GuidanceMode.VISION or shadow_pipeline is not None:
            message = (
                f"sensor read failed at tick {tick}: {e}; "
                "refusing to integrate a fabricated IMU sample"
            )
            print(f"[SITL] {message}")
            ctx.stop_recipes()
            raise RuntimeError(message) from e

    # Send the command retained on the previous tick. A command change resets
    # all sixteen channels, including the ten unused channels, to deterministic
    # values; unchanged commands reuse that complete packet in the hot loop.
    command_sent = s.rc_latch.command_for_exchange()
    if command_sent != _rc_channels_command[0]:
        command_sent.fill_channels(_rc_channels_buffer)
        _rc_channels_command[0] = command_sent
    fdm = buf.build_fdm()
    _rc_packet.timestamp = packet_time

    s.lockstep_response = False
    s.motor_response = False
    try:
        # Synchronous lockstep: send FDM+RC, wait for motor response.
        # Motor order is native Betaflight Quad-X: BR(0), FR(1), BL(2), FL(3).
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
        pass  # Timeouts expected during bootgrace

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

    # Healthy held truth ticks do not build public progress, immutable guidance
    # inputs, or run navigation/PD. The cheap raw guard preserves physics-rate
    # invalid-input/crossing rejection; persistent FAULT feedback stays full-rate.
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
        if guidance_mode is GuidanceMode.VISION:
            update = GuidanceUpdate(**update_values)
            next_control = command_source.update(update)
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
            _write_navigation(ctx, command_source.last_step)
        elif guidance_mode is GuidanceMode.TRUTH:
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

    # Most guidance ticks select the same command (manual input arrives at
    # about 100 Hz). Preserve the one-tick latch while avoiding an 8 kHz stream
    # of identical allocations and DB telemetry writes.
    if next_control != s.selected_control:
        s.selected_control = next_control
        s.rc_latch.retain_for_next_tick(semantic_to_rc(next_control))
    # This is the command retained for the next lockstep exchange; hold grading
    # below deliberately uses ``command_sent`` (the command actually exchanged).
    next_command = s.rc_latch.command_for_exchange()
    if next_command != s.rc_telemetry:
        ctx.write_component("drone.rc_command", next_command.as_array())
        s.rc_telemetry = next_command

    if shadow_pipeline is not None:
        progress = referee.progress()
        shadow_step = shadow_pipeline.observe(
            GuidanceUpdate(
                sim_time=t,
                tick=tick,
                gyro=gyro,
                accel=accel,
                barometer=barometer,
                barometer_fresh=barometer_fresh and sensor_read_succeeded,
                magnetometer=magnetometer,
                magnetometer_fresh=magnetometer_fresh and sensor_read_succeeded,
                frame=frame,
                frame_time=frame_time,
                frame_fresh=frame_fresh,
                last_gate_passed=progress.last_gate_passed,
                next_gate_index=progress.next_gate_index,
                gate_count=progress.gate_count,
                gate_inner_size=progress.gate_inner_size,
            ),
            on_pad=command_source.controller.on_pad,
        )
        _write_navigation(ctx, shadow_step)
        if (
            shadow_referee is not None
            and shadow_step.estimate is not None
            and sensor_read_succeeded
            and world_pos is not None
            and world_vel is not None
        ):
            shadow_referee.observe(command_source.phase, shadow_step.estimate, world_pos, world_vel)

    # Referee scoring is the final post-step stage. It always consumes truth,
    # independent of guidance mode, while guidance sees only the public progress
    # snapshot constructed above (therefore a pass becomes visible next tick).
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

    if vision_hold_referee is not None:
        vision_hold_referee.observe_truth(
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
            tracking=command_source.tracking,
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

    # Print status every second
    if t - last_print[0] >= 1.0:
        armed = "ARMED" if np.any(s.motors > 0.02) else "DISARMED"
        elapsed = time.time() - start_time[0]
        rate = t / elapsed if elapsed > 0 else 0

        # Get current position for debug output
        try:
            pos = np.array(ctx.read_component("drone.world_pos"))
            z_pos = pos[6] if len(pos) > 6 else pos[2]  # world_pos is [qw,qx,qy,qz,x,y,z]
            vel = np.array(ctx.read_component("drone.world_vel"))
            z_vel = vel[5] if len(vel) > 5 else vel[2]  # world_vel is [wx,wy,wz,vx,vy,vz]
            pos_str = f"z={z_pos:+.2f}m vz={z_vel:+.2f}m/s"
        except Exception:
            pos_str = "z=?.??m"

        # DEBUG: Check what motor values the physics is seeing
        try:
            motor_cmd_db = np.array(ctx.read_component("drone.motor_command"))
            motor_thrust = np.array(ctx.read_component("drone.motor_thrust"))
            body_thrust = np.array(ctx.read_component("drone.body_thrust"))
            force = np.array(ctx.read_component("drone.force"))
            world_pos = np.array(ctx.read_component("drone.world_pos"))
            # body_thrust layout: [τx, τy, τz, fx, fy, fz]
            # world_pos layout: [qx, qy, qz, qw, x, y, z] (Elodin scalar-last format)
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

    # Check if simulation is complete - print summary and exit
    if tick >= MAX_TICKS - 1:
        b.stop()
        ctx.stop_recipes()
        elapsed = time.time() - start_time[0]

        # Read final position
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

            # C0 applies only to the default scripted source. Manual mode may
            # legitimately remain disarmed for the entire run.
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
    Vision and shadow runs use the same sticky failure record, so a swallowed
    callback error cannot exit 0 after a previously satisfied hold or shadow
    qualification. Other scenarios retain their existing grading and shutdown
    behavior.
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
        # KeyboardInterrupt/SystemExit are PyErr too: record before re-raising.
        # The outer finally still emits the course result exactly once.
        if callback_execution is not None:
            callback_execution.record_error(error)
        raise


# Return the next non-existent filename with auto-incremented
# number if the pattern ends in Xs.
#
# e.g., `next_filename("sim_sitlXXX") -> "sim_sitl001"`
# `next_filename("sim_sitl_mine") -> "sim_sitl_mine"`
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


# --- Run Simulation ---
# world.run() creates a CLI - use with:
#   python3 examples/betaflight-sitl/main.py run
#   elodin run examples/betaflight-sitl/main.py
#   elodin editor examples/betaflight-sitl/main.py

db_filename = next_filename("betaflight_dbXXX")
try:
    world.run(
        system,
        simulation_rate=config.pid_rate,
        generate_real_time=True,
        max_ticks=config.total_sim_ticks,
        post_step=sitl_post_step,
        db_path=db_filename,
        interactive=False,
    )
finally:
    # The CLI imports this file once to generate a recipe before starting the
    # simulation child. Callback entry, not successful bridge initialization,
    # proves execution started: even a swallowed first-tick setup error must
    # produce one failing result rather than look like recipe generation.
    if simulation_started[0]:
        emit_final_results()
        finish_recording()
# `world.run()` won't reach here unless `interactive` is false.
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
        hold_exit_code=(
            vision_hold_result[0].exit_code
            if vision_hold_result[0]
            else truth_hold_result[0].exit_code
            if truth_hold_result[0]
            else None
        ),
        shadow_exit_code=shadow_result[0].exit_code if shadow_result[0] else None,
        c0_passed=c0_result[0].passed if c0_result[0] else None,
        referee_exit_code=referee_audit_result[0].exit_code if referee_audit_result[0] else None,
        axis_passed=axis_audit.passed if axis_audit is not None else None,
        camera_accepted=fpv_report[0].accepted if fpv_report[0] is not None else None,
        recording_failed=recording_failed[0] if RECORD_DIR is not None else None,
    )
    if exit_code:
        sys.exit(exit_code)
