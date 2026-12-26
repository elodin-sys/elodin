"""Pure mission controller and thin truth adapter for Betaflight SITL.

Normal mission inputs are frame-neutral navigation and gate values. The truth
adapter alone converts ENU/scalar-last truth and validates raw gyro samples.
Attitude sticks retain the measured semantic signs from the Package D audit.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace
from types import MappingProxyType

from controls import SemanticControl, TruthGuidanceUpdate, TruthState

Vec3 = tuple[float, float, float]


class GuidancePhase(enum.IntEnum):
    """Stable ``drone.guidance_mode`` numeric mapping (0 means disabled)."""

    DISABLED = 0
    ARM = 1
    TAKEOFF = 2
    HOVER = 3
    ACQUIRE = 4
    HOLD = 5
    FAULT = 6
    COMMIT = 7
    SEARCH = 8  # Reserved for Package K; never entered by truth guidance.
    FINISH = 9


GUIDANCE_PHASE_NAMES = MappingProxyType({phase.value: phase.name for phase in GuidancePhase})
# Vision ACQUIRE would enter SEARCH after this long without TRACKING. Until
# Package K adds SEARCH, that timeout is a FAULT.
VISION_TRACK_WAIT_S = 3.0


@dataclass(frozen=True, slots=True)
class TruthGuidanceConfig:
    """Focused controller, mission timing, and RC-limit configuration."""

    simulation_duration_s: float = 45.0
    standoff_distance_m: float = 4.0
    boot_grace_s: float = 5.0
    arm_settle_s: float = 0.6
    arm_timeout_s: float = 12.0
    takeoff_timeout_s: float = 16.0
    hover_timeout_s: float = 6.0
    acquire_timeout_s: float = 22.0
    hold_timeout_s: float = 60.0
    takeoff_climb_rate_mps: float = 0.20
    takeoff_position_tolerance_m: float = 0.20
    takeoff_velocity_tolerance_mps: float = 0.20
    takeoff_dwell_s: float = 0.5
    hover_position_tolerance_m: float = 0.20
    hover_velocity_tolerance_mps: float = 0.18
    hover_dwell_s: float = 0.75
    acquire_position_tolerance_m: float = 0.25
    acquire_velocity_tolerance_mps: float = 0.20
    acquire_dwell_s: float = 1.0
    kp_xy: float = 0.7
    kv_xy: float = 1.5
    max_horizontal_speed_mps: float = 0.8
    max_horizontal_accel_mps2: float = 1.5
    max_tilt_rad: float = math.radians(9.5)
    stick_angle_rad_per_unit: float = math.radians(20.0)
    max_horizontal_stick: float = 0.48
    kp_altitude: float = 0.075
    kd_altitude: float = 0.12
    hover_rc_trim: float = 0.13
    throttle_min: float = 0.10
    throttle_max: float = 0.32
    yaw_kp: float = 0.5
    yaw_rate_damping: float = 0.10
    max_yaw_stick: float = 0.15
    gate_brake_accel_mps2: float = 0.8
    gate_brake_reaction_s: float = 0.5
    gate_brake_margin_m: float = 0.9
    gate_safety_slab_m: float = 2.0
    profile: str = "hold"
    race_hold_dwell_s: float = 1.0
    race_alignment_yaw_rad: float = math.radians(5.0)
    commit_timeout_s: float = 8.0
    commit_exit_distance_m: float = 2.0
    commit_speed_mps: float = 1.5
    missed_gate_distance_m: float = 1.5
    pad_settle_s: float = 0.5
    pad_velocity_tolerance_mps: float = 0.05
    finish_settle_s: float = 0.5
    landing_rate_mps: float = 0.4
    landing_reference_depth_m: float = 0.30
    landing_altitude_tolerance_m: float = 0.01
    landing_speed_mps: float = 0.18
    landing_dwell_s: float = 0.5

    @classmethod
    def for_course(cls, course_name: str) -> TruthGuidanceConfig:
        """Select the shared mission profile without changing qualified E gains."""

        if course_name in ("none", "single"):
            return cls()
        if course_name == "c1_straight":
            return cls(
                profile="race",
                simulation_duration_s=60.0,
                takeoff_climb_rate_mps=0.4,
                kp_xy=1.2,
                kv_xy=2.5,
                max_horizontal_speed_mps=1.5,
                max_horizontal_accel_mps2=2.0,
            )
        raise ValueError(f"unknown guidance course: {course_name!r}")

    def __post_init__(self) -> None:
        if self.profile not in ("hold", "race"):
            raise ValueError("profile must be 'hold' or 'race'")
        positive = (
            "simulation_duration_s",
            "standoff_distance_m",
            "arm_settle_s",
            "arm_timeout_s",
            "takeoff_timeout_s",
            "hover_timeout_s",
            "acquire_timeout_s",
            "hold_timeout_s",
            "takeoff_climb_rate_mps",
            "kp_xy",
            "kv_xy",
            "max_horizontal_speed_mps",
            "max_horizontal_accel_mps2",
            "max_tilt_rad",
            "stick_angle_rad_per_unit",
            "max_horizontal_stick",
            "kp_altitude",
            "kd_altitude",
            "hover_rc_trim",
            "throttle_max",
            "yaw_kp",
            "max_yaw_stick",
            "gate_brake_accel_mps2",
            "gate_brake_margin_m",
            "gate_safety_slab_m",
            "race_hold_dwell_s",
            "race_alignment_yaw_rad",
            "commit_timeout_s",
            "commit_exit_distance_m",
            "commit_speed_mps",
            "missed_gate_distance_m",
            "pad_settle_s",
            "pad_velocity_tolerance_mps",
            "finish_settle_s",
            "landing_rate_mps",
            "landing_reference_depth_m",
            "landing_altitude_tolerance_m",
            "landing_speed_mps",
            "landing_dwell_s",
        )
        nonnegative = (
            "boot_grace_s",
            "takeoff_position_tolerance_m",
            "takeoff_velocity_tolerance_mps",
            "takeoff_dwell_s",
            "hover_position_tolerance_m",
            "hover_velocity_tolerance_mps",
            "hover_dwell_s",
            "acquire_position_tolerance_m",
            "acquire_velocity_tolerance_mps",
            "acquire_dwell_s",
            "gate_brake_reaction_s",
            "yaw_rate_damping",
            "throttle_min",
        )
        for name in positive + nonnegative:
            raw_value = getattr(self, name)
            if isinstance(raw_value, bool):
                # Preserve the qualified configuration's public exception type.
                raise ValueError(f"{name} must be a finite number")  # noqa: TRY004
            value = float(raw_value)
            if not math.isfinite(value) or value < 0.0 or (name in positive and value <= 0.0):
                polarity = "positive" if name in positive else "non-negative"
                raise ValueError(f"{name} must be finite and {polarity}")
            object.__setattr__(self, name, value)
        if self.throttle_min > self.hover_rc_trim or self.hover_rc_trim > self.throttle_max:
            raise ValueError("throttle limits must contain hover_rc_trim")
        if self.throttle_max > 1.0:
            raise ValueError("normalized throttle limits must not exceed one")
        if self.max_tilt_rad >= math.pi / 2.0:
            raise ValueError("max_tilt_rad must be less than 90 degrees")
        if self.max_horizontal_stick > 1.0 or self.max_yaw_stick > 1.0:
            raise ValueError("normalized stick limits must not exceed one")


class TrackState(enum.IntEnum):
    """Public gate tracking codes, shared with future navigation telemetry."""

    TENTATIVE = 1
    TRACKING = 2
    COASTING = 3
    LOST = 4


def _finite_vector(values, name: str) -> Vec3:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain three finite values") from exc
    if len(result) != 3 or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain three finite values")
    return result


def _finite_scalar(value, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class NavState:
    """Body origin, velocity and heading in one gravity-aligned frame.

    Position/velocity are metres and metres/second; yaw and body-z gyro rate
    are radians and radians/second. Inputs are copied to immutable finite values.
    """

    position: Vec3
    velocity: Vec3
    yaw: float
    yaw_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _finite_vector(self.position, "position"))
        object.__setattr__(self, "velocity", _finite_vector(self.velocity, "velocity"))
        object.__setattr__(self, "yaw", _finite_scalar(self.yaw, "yaw"))
        object.__setattr__(self, "yaw_rate", _finite_scalar(self.yaw_rate, "yaw_rate"))


@dataclass(frozen=True, slots=True)
class GateTarget:
    """Gate geometry in the navigation frame, plus observational track metadata.

    The hold profile latches the first target, preserving E's behavior. The race
    profile accepts the current ordered target and its tracking metadata.
    """

    index: int
    center: Vec3
    yaw: float
    inner_size: float
    track: TrackState
    age: float

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("gate index must be a non-negative integer")
        object.__setattr__(self, "center", _finite_vector(self.center, "center"))
        object.__setattr__(self, "yaw", _finite_scalar(self.yaw, "yaw"))
        size = _finite_scalar(self.inner_size, "inner_size")
        age = _finite_scalar(self.age, "age")
        if size <= 0.0:
            raise ValueError("inner_size must be positive")
        if age < 0.0:
            raise ValueError("age must be non-negative")
        if not isinstance(self.track, TrackState):
            raise TypeError("track must be a TrackState")
        object.__setattr__(self, "inner_size", size)
        object.__setattr__(self, "age", age)

    @property
    def normal(self) -> Vec3:
        return (math.cos(self.yaw), math.sin(self.yaw), 0.0)

    def to_local(self, position: Vec3) -> Vec3:
        dx = float(position[0]) - self.center[0]
        dy = float(position[1]) - self.center[1]
        dz = float(position[2]) - self.center[2]
        cosine = math.cos(self.yaw)
        sine = math.sin(self.yaw)
        return (cosine * dx + sine * dy, -sine * dx + cosine * dy, dz)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add_scaled(a: Vec3, b: Vec3, scale: float) -> Vec3:
    return (a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2])


def _norm(vector: Vec3) -> float:
    return math.hypot(*vector)


def _clip_vector(vector: Vec3, maximum: float) -> Vec3:
    magnitude = _norm(vector)
    if magnitude <= maximum or magnitude <= 1.0e-15:
        return vector
    scale = maximum / magnitude
    return (vector[0] * scale, vector[1] * scale, vector[2] * scale)


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi]`` without a discontinuity near zero."""

    return math.remainder(angle, math.tau)


def _yaw_from_xyzw(quaternion: tuple[float, float, float, float]) -> float:
    x, y, z, w = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class MissionController:
    """Shared hold/race mission controller behind frame-neutral inputs.

    Normal updates use only NavState, GateTarget, simulation time and public
    race progress. Hold retains E's first-target latch and exact control law;
    race retargets only on the referee's ordered pass events.
    """

    def __init__(self, config: TruthGuidanceConfig | None = None, *, vision: bool = False):
        self.config = config or TruthGuidanceConfig()
        self._vision = bool(vision)
        self.phase = GuidancePhase.ARM
        self.phase_started_at: float | None = None
        self.failure_reason: str | None = None
        self.braking_active = False
        self._gate: GateTarget | None = None
        self._target: Vec3 | None = None
        self._launch_position: Vec3 | None = None
        self._target_altitude: float | None = None
        self._last_valid_state: NavState | None = None
        self._last_time: float | None = None
        self._dwell_since: float | None = None
        self._arm_requested_at: float | None = None
        self._arm_requested = False
        self._previous_gate_local_x: float | None = None
        self._fault_target: Vec3 | None = None
        self._fault_altitude: float | None = None
        self._race_gate_count: int | None = None
        self._pad_settle_since: float | None = None
        self._pad_altitude: float | None = None
        self._arm_sequence_interrupted = False
        self._descent_started_at: float | None = None
        self._descent_start_altitude: float | None = None
        self._disarmed = False
        self._untracked_since: float | None = None

    @property
    def on_pad(self) -> bool:
        """True until the first arm request. The navigator does not infer this."""

        return not self._arm_requested

    @property
    def phase_code(self) -> int:
        return int(self.phase)

    @property
    def target(self) -> Vec3 | None:
        return self._target

    @property
    def gate_target(self) -> GateTarget | None:
        return self._gate

    @property
    def last_valid_nav(self) -> NavState | None:
        """Last accepted normal feedback; rejected updates never replace it."""

        return self._last_valid_state

    def _accept_time(self, sim_time: float) -> bool:
        if not math.isfinite(sim_time) or sim_time < 0.0:
            self._enter_fault("invalid_sim_time", self._last_time)
            return False
        if self._last_time is not None and sim_time < self._last_time:
            self._enter_fault("nonmonotonic_sim_time", self._last_time)
            return False
        self._last_time = sim_time
        return True

    def reject_update(
        self, sim_time: float, reason: str, feedback_nav: NavState | None
    ) -> SemanticControl:
        """Reject an adapter input without accepting a new last-valid snapshot.

        Error ingress is separate from normal mission inputs. Optional generic
        feedback may still control the fault hold. Time errors take priority;
        the first fault reason/target remains latched. Adapters must not pass
        raw truth, sensor arrays or I/O here.
        """

        if self._accept_time(sim_time):
            self._enter_fault(reason, sim_time)
        return self._fault_control(feedback_nav)

    def update(
        self,
        sim_time: float,
        nav: NavState | None,
        gate: GateTarget | None,
        *,
        last_gate_passed: int = -1,
        next_gate_index: int | None = None,
        gate_count: int = 0,
    ) -> SemanticControl:
        """Advance one tick; only referee progress can advance the race target."""

        if not self._accept_time(sim_time):
            return self._fault_control(nav)
        if nav is None:
            self._enter_fault("invalid_truth", sim_time)  # Stable Package E reason.
            return self._fault_control(nav)
        self._last_valid_state = nav
        if self.phase_started_at is None:
            self.phase_started_at = sim_time
        if self._gate is None:
            if self._vision and (gate is None or gate.track is not TrackState.TRACKING):
                if self.phase is GuidancePhase.ARM and not self._arm_requested:
                    self._observe_pad(sim_time, nav)
                return SemanticControl.safe()
            if gate is None:
                self._enter_fault("missing_gate", sim_time)
                return self._fault_control(nav)
            self._gate = gate
            self._target = self._standoff_target(self._gate, self.config.standoff_distance_m)
            self._launch_position = nav.position
            self._target_altitude = self._gate.center[2]
            if self._vision:
                # Arm timing starts when a track exists, not during the wait.
                self.phase_started_at = sim_time

        if self._vision and self._gate is not None:
            if gate is None and self.phase is GuidancePhase.ARM:
                # The pad track can reset around the boot grace. Stay disarmed
                # and wait until the gate is TRACKING again.
                self._gate = None
                self._target = None
                self._previous_gate_local_x = None
                self._arm_requested = False
                self._arm_requested_at = None
                self._arm_sequence_interrupted = True
                self._observe_pad(sim_time, nav)
                return SemanticControl.safe()
            if gate is None or gate.track is TrackState.LOST:
                self._enter_fault("lost_track", sim_time)
                return self._fault_control(nav)
            if self.phase is GuidancePhase.ARM and gate.track is not TrackState.TRACKING:
                # A coast is not a lost track, but it is not enough to arm.
                self._arm_requested = False
                self._arm_requested_at = None
                self._arm_sequence_interrupted = True
                self._observe_pad(sim_time, nav)
                return SemanticControl.safe()
            if gate.index == self._gate.index:
                self._gate = gate
                self._target = self._standoff_target(self._gate, self.config.standoff_distance_m)
                self._target_altitude = self._gate.center[2]
            if self.phase is GuidancePhase.ARM and self._arm_sequence_interrupted:
                # Restart the arming timeout after a tracking interruption.
                self.phase_started_at = sim_time
                self._arm_sequence_interrupted = False

        if self.config.profile == "race":
            self._race_progress(sim_time, gate, last_gate_passed, next_gate_index, gate_count)
        local_x = self._gate.to_local(nav.position)[0]
        crossed = self._crossed_forward_plane(self._previous_gate_local_x, local_x)
        self._previous_gate_local_x = local_x
        if self.config.profile == "hold":
            if crossed or last_gate_passed >= 0:
                self._enter_fault("gate_crossing", sim_time)
        elif crossed and self.phase not in (GuidancePhase.COMMIT, GuidancePhase.FINISH):
            self._enter_fault("uncommitted_crossing", sim_time)
        if self.phase is GuidancePhase.FAULT:
            return self._fault_control(nav)

        if self.phase is GuidancePhase.ARM:
            if (self.config.profile == "race" or self._vision) and not self._arm_requested:
                # Initialization is on the pad, but the spawn begins above it.
                # Only settled, accepted pre-arm navigation supplies its height;
                # freeze the reference before requesting any powered flight.
                self._observe_pad(sim_time, nav)
            if sim_time < self.config.boot_grace_s:
                return SemanticControl.safe()
            if (self.config.profile == "race" or self._vision) and self._pad_altitude is None:
                if sim_time - self.phase_started_at >= self.config.arm_timeout_s:
                    self._enter_fault("unsettled_pad", sim_time)
                return SemanticControl.safe()
            self._arm_requested = True
            if self._arm_requested_at is None:
                self._arm_requested_at = sim_time
            # ARM sequencing is simulation-time deterministic. Actual exchanged
            # command/lockstep/motor evidence belongs only to the host grader.
            if sim_time - self._arm_requested_at + 1.0e-12 >= self.config.arm_settle_s:
                self._transition(GuidancePhase.TAKEOFF, sim_time)
            elif sim_time - (self.phase_started_at or 0.0) >= self.config.arm_timeout_s and (
                not self._vision or self._arm_requested
            ):
                self._arm_requested = False
                self._enter_fault("arm_timeout", sim_time)
                return self._fault_control(nav)
            else:
                return SemanticControl(armed=True, angle_mode=True)

        state = nav
        if self.phase is GuidancePhase.TAKEOFF:
            elapsed = max(0.0, sim_time - (self.phase_started_at or sim_time))
            altitude_setpoint = min(
                self._target_altitude,
                self._launch_position[2] + self.config.takeoff_climb_rate_mps * elapsed,
            )
            launch_xy_error = math.hypot(
                self._launch_position[0] - nav.position[0],
                self._launch_position[1] - nav.position[1],
            )
            if (
                abs(self._target_altitude - nav.position[2])
                <= self.config.takeoff_position_tolerance_m
                and abs(nav.velocity[2]) <= self.config.takeoff_velocity_tolerance_mps
                and launch_xy_error <= self.config.takeoff_position_tolerance_m
            ):
                if self._dwell(sim_time, self.config.takeoff_dwell_s):
                    self._transition(GuidancePhase.HOVER, sim_time)
            else:
                self._dwell_since = None
            if self.phase is GuidancePhase.TAKEOFF and elapsed >= self.config.takeoff_timeout_s:
                self._enter_fault("takeoff_timeout", sim_time)
            if self.phase is GuidancePhase.TAKEOFF:
                return self._position_control(
                    state,
                    self._launch_position,
                    altitude_setpoint,
                    self._gate.yaw,
                )

        if self.phase is GuidancePhase.HOVER:
            launch_xy_error = math.hypot(
                self._launch_position[0] - nav.position[0],
                self._launch_position[1] - nav.position[1],
            )
            altitude_error = abs(self._target_altitude - nav.position[2])
            if (
                launch_xy_error <= self.config.hover_position_tolerance_m
                and altitude_error <= self.config.hover_position_tolerance_m
                and _norm(nav.velocity) <= self.config.hover_velocity_tolerance_mps
            ):
                if self._dwell(sim_time, self.config.hover_dwell_s):
                    self._transition(GuidancePhase.ACQUIRE, sim_time)
            else:
                self._dwell_since = None
            elapsed = sim_time - (self.phase_started_at or sim_time)
            if self.phase is GuidancePhase.HOVER and elapsed >= self.config.hover_timeout_s:
                self._enter_fault("hover_timeout", sim_time)
            if self.phase is GuidancePhase.HOVER:
                return self._position_control(
                    state,
                    self._launch_position,
                    self._target_altitude,
                    self._gate.yaw,
                )

        if self.phase is GuidancePhase.ACQUIRE:
            if self._vision and self._gate.track is not TrackState.TRACKING:
                # The seconds spent untracked are not part of the acquire dwell.
                self._dwell_since = None
                if self._untracked_since is None:
                    self._untracked_since = sim_time
                elif sim_time - self._untracked_since >= VISION_TRACK_WAIT_S:
                    self._enter_fault("track_timeout", sim_time)
                    return self._fault_control(nav)
                return self._position_control(
                    state,
                    nav.position,
                    nav.position[2],
                    self._gate.yaw,
                )
            self._untracked_since = None
            target_error = _sub(self._target, nav.position)
            if (
                _norm(target_error) <= self.config.acquire_position_tolerance_m
                and _norm(nav.velocity) <= self.config.acquire_velocity_tolerance_mps
            ):
                if self._dwell(sim_time, self.config.acquire_dwell_s):
                    self._transition(GuidancePhase.HOLD, sim_time)
            else:
                self._dwell_since = None
            elapsed = sim_time - (self.phase_started_at or sim_time)
            if self.phase is GuidancePhase.ACQUIRE and elapsed >= self.config.acquire_timeout_s:
                self._enter_fault("acquire_timeout", sim_time)
            if self.phase is GuidancePhase.ACQUIRE:
                return self._position_control(
                    state,
                    self._target,
                    self._target_altitude,
                    self._gate.yaw,
                )

        if self.phase is GuidancePhase.HOLD:
            if self.config.profile == "race":
                aligned = (
                    _norm(_sub(self._target, nav.position))
                    <= self.config.acquire_position_tolerance_m
                    and _norm(nav.velocity) <= self.config.acquire_velocity_tolerance_mps
                    and abs(wrap_to_pi(self._gate.yaw - nav.yaw))
                    < self.config.race_alignment_yaw_rad
                    and self._gate.track is TrackState.TRACKING
                )
                if aligned:
                    if self._dwell(sim_time, self.config.race_hold_dwell_s):
                        self._transition(GuidancePhase.COMMIT, sim_time)
                else:
                    self._dwell_since = None
            elapsed = sim_time - (self.phase_started_at or sim_time)
            if elapsed >= self.config.hold_timeout_s:
                self._enter_fault("hold_timeout", sim_time)
            elif self.phase is GuidancePhase.HOLD:
                return self._position_control(
                    state,
                    self._target,
                    self._target_altitude,
                    self._gate.yaw,
                )

        if self.phase is GuidancePhase.COMMIT:
            if self._gate.track is TrackState.LOST:
                self._enter_fault("lost_track", sim_time)
            elif local_x > self.config.missed_gate_distance_m:
                self._enter_fault("missed_gate", sim_time)
            elif sim_time - self.phase_started_at >= self.config.commit_timeout_s:
                self._enter_fault("commit_timeout", sim_time)
            else:
                return self._position_control(
                    state,
                    _add_scaled(
                        self._gate.center, self._gate.normal, self.config.commit_exit_distance_m
                    ),
                    self._target_altitude,
                    self._gate.yaw,
                )

        if self.phase is GuidancePhase.FINISH:
            return self._finish_control(sim_time, state)
        return self._fault_control(nav)

    def _observe_pad(self, sim_time: float, nav: NavState) -> None:
        if _norm(nav.velocity) <= self.config.pad_velocity_tolerance_mps:
            if self._pad_settle_since is None:
                self._pad_settle_since = sim_time
            if sim_time - self._pad_settle_since + 1.0e-12 >= self.config.pad_settle_s:
                self._pad_altitude = nav.position[2]
        else:
            self._pad_settle_since = None
            self._pad_altitude = None

    def _finish_control(self, sim_time: float, nav: NavState) -> SemanticControl:
        """Brake, then power down onto the captured pad before safe disarm.

        Near-pad height/speed are navigation eligibility, not physical contact
        or tilt proof. The independent host grader checks actual flight safety,
        ground settling, tilt, exchanged disarm and stopped motors separately.
        """

        if self._disarmed:
            return SemanticControl.safe()
        if self._descent_started_at is None:
            if (
                _norm(_sub(self._target, nav.position)) <= self.config.acquire_position_tolerance_m
                and _norm(nav.velocity) <= self.config.acquire_velocity_tolerance_mps
            ):
                if self._dwell(sim_time, self.config.finish_settle_s):
                    self._descent_started_at = sim_time
                    self._descent_start_altitude = nav.position[2]
                    self._dwell_since = None
            else:
                self._dwell_since = None
        altitude = self._target_altitude
        if self._descent_started_at is not None:
            # A bounded below-pad reference unloads thrust under the existing PD
            # while the plant's contact constraint settles the powered vehicle.
            # Never disarm suspended at +0.15: that drop can violate descent safety.
            altitude = max(
                self._pad_altitude - self.config.landing_reference_depth_m,
                self._descent_start_altitude
                - self.config.landing_rate_mps * (sim_time - self._descent_started_at),
            )
            if self._touchdown_ready(sim_time, nav, self._pad_altitude):
                self._disarmed = True
                self._arm_requested = False
                return SemanticControl.safe()
        return self._position_control(nav, self._target, altitude, self._gate.yaw)

    def _touchdown_ready(self, sim_time: float, nav: NavState, pad: float) -> bool:
        if (
            nav.position[2] <= pad + self.config.landing_altitude_tolerance_m
            and _norm(nav.velocity) <= self.config.landing_speed_mps
        ):
            return self._dwell(sim_time, self.config.landing_dwell_s)
        self._dwell_since = None
        return False

    def _vision_fault_control(
        self, sim_time: float | None, nav: NavState | None
    ) -> SemanticControl:
        """Brake, descend to the pad plane, then disarm. Truth faults do not use this."""

        state = nav or self._last_valid_state
        if sim_time is None or self._disarmed or state is None or not self._arm_requested:
            return SemanticControl.safe()
        if self._descent_started_at is None:
            self._descent_started_at = sim_time
            self._descent_start_altitude = state.position[2]
            if self._fault_target is None:
                self._fault_target = state.position
        pad = self._pad_altitude
        if pad is None:
            pad = (
                self._launch_position[2] if self._launch_position is not None else state.position[2]
            )
        altitude = max(
            pad,
            self._descent_start_altitude
            - self.config.landing_rate_mps * (sim_time - self._descent_started_at),
        )
        if self._touchdown_ready(sim_time, state, pad):
            self._disarmed = True
            self._arm_requested = False
            return SemanticControl.safe()
        yaw = self._gate.yaw if self._gate is not None else state.yaw
        hold = self._fault_target if self._fault_target is not None else state.position
        return self._position_control(state, hold, altitude, yaw)

    def _race_progress(
        self,
        sim_time: float,
        gate: GateTarget | None,
        last_gate_passed: int,
        next_gate_index: int | None,
        gate_count: int,
    ) -> None:
        """Validate held/ordered progress; geometry alone never awards a pass."""

        if self.phase is GuidancePhase.FAULT:
            return
        if self._race_gate_count is None:
            if self._gate.index != 0:
                self._enter_fault("invalid_progress", sim_time)
                return
            self._race_gate_count = gate_count
        if gate_count != self._race_gate_count:
            self._enter_fault("course_changed", sim_time)
            return
        if (
            isinstance(gate_count, bool)
            or not isinstance(gate_count, int)
            or gate_count <= 0
            or isinstance(last_gate_passed, bool)
            or not isinstance(last_gate_passed, int)
            or not -1 <= last_gate_passed < gate_count
        ):
            self._enter_fault("invalid_progress", sim_time)
            return
        expected_next = last_gate_passed + 1 if last_gate_passed + 1 < gate_count else None
        if (
            next_gate_index != expected_next
            or isinstance(next_gate_index, bool)
            or (next_gate_index is not None and not isinstance(next_gate_index, int))
        ):
            self._enter_fault("invalid_progress", sim_time)
            return
        if self.phase is GuidancePhase.FINISH:
            if last_gate_passed != gate_count - 1:
                self._enter_fault("unexpected_pass_event", sim_time)
            return
        if last_gate_passed == self._gate.index:
            if self.phase is not GuidancePhase.COMMIT:
                self._enter_fault("unexpected_pass_event", sim_time)
                return
            self._previous_gate_local_x = None
            if next_gate_index is None:
                self._target = _add_scaled(
                    self._gate.center, self._gate.normal, self.config.commit_exit_distance_m
                )
                self._transition(GuidancePhase.FINISH, sim_time)
                return
            if gate is None or gate.index != next_gate_index:
                self._enter_fault("missing_gate", sim_time)
                return
            self._gate = gate
            self._target = self._standoff_target(gate, self.config.standoff_distance_m)
            self._target_altitude = gate.center[2]
            self._transition(GuidancePhase.ACQUIRE, sim_time)
        elif last_gate_passed != self._gate.index - 1:
            self._enter_fault("unexpected_pass_event", sim_time)
            return
        if gate is None or gate.index != next_gate_index:
            self._enter_fault("missing_gate", sim_time)
            return
        self._gate = gate
        self._target = self._standoff_target(gate, self.config.standoff_distance_m)
        self._target_altitude = gate.center[2]

    @staticmethod
    def _standoff_target(gate: GateTarget, distance: float = 4.0) -> Vec3:
        normal = gate.normal
        return (
            gate.center[0] - distance * normal[0],
            gate.center[1] - distance * normal[1],
            gate.center[2],
        )

    @staticmethod
    def _crossed_forward_plane(previous_x: float | None, current_x: float) -> bool:
        return previous_x is not None and previous_x < 0.0 <= current_x

    def _transition(self, phase: GuidancePhase, sim_time: float) -> None:
        self.phase = phase
        self.phase_started_at = sim_time
        self._dwell_since = None

    def _enter_fault(self, reason: str, sim_time: float | None) -> None:
        if self.phase is not GuidancePhase.FAULT:
            if self._last_valid_state is not None:
                self._fault_target = self._last_valid_state.position
                self._fault_altitude = self._last_valid_state.position[2]
            else:
                self._fault_target = self._launch_position
                self._fault_altitude = self._target_altitude
            self.phase = GuidancePhase.FAULT
            self.phase_started_at = sim_time
            self.failure_reason = reason
            self._dwell_since = None

    def _dwell(self, sim_time: float, duration: float) -> bool:
        if self._dwell_since is None:
            self._dwell_since = sim_time
        return sim_time - self._dwell_since + 1.0e-12 >= duration

    def _fault_control(self, nav: NavState | None) -> SemanticControl:
        if self._vision:
            return self._vision_fault_control(self._last_time, nav)
        state = nav or self._last_valid_state
        if self._disarmed or state is None or not self._arm_requested:
            return SemanticControl.safe()
        if self._gate is None or self._target is None or self._launch_position is None:
            return SemanticControl(armed=True, angle_mode=True)
        return self._position_control(
            state,
            self._fault_target if self._fault_target is not None else self._target,
            self._fault_altitude if self._fault_altitude is not None else self._target_altitude,
            self._gate.yaw,
        )

    def _position_control(
        self,
        state: NavState,
        target: Vec3,
        altitude_setpoint: float,
        yaw_setpoint: float,
    ) -> SemanticControl:
        self.braking_active = False
        position_error = (target[0] - state.position[0], target[1] - state.position[1], 0.0)
        speed_limit = (
            self.config.commit_speed_mps
            if self.phase is GuidancePhase.COMMIT
            else self.config.max_horizontal_speed_mps
        )
        velocity_setpoint = _clip_vector(
            (self.config.kp_xy * position_error[0], self.config.kp_xy * position_error[1], 0.0),
            speed_limit,
        )
        acceleration = (
            self.config.kv_xy * (velocity_setpoint[0] - state.velocity[0]),
            self.config.kv_xy * (velocity_setpoint[1] - state.velocity[1]),
            0.0,
        )

        gate = self._gate
        if gate is not None and self.phase not in (GuidancePhase.COMMIT, GuidancePhase.FINISH):
            local_x = gate.to_local(state.position)[0]
            forward_velocity = _dot(state.velocity, gate.normal)
            distance_to_plane = -local_x
            stopping_distance = (
                max(0.0, forward_velocity) ** 2 / (2.0 * self.config.gate_brake_accel_mps2)
                + self.config.gate_brake_reaction_s * max(0.0, forward_velocity)
                + self.config.gate_brake_margin_m
            )
            if local_x >= -self.config.gate_safety_slab_m or (
                local_x < 0.0 and distance_to_plane <= stopping_distance
            ):
                forward_acceleration = _dot(acceleration, gate.normal)
                if forward_velocity > 0.05:
                    forward_acceleration = min(
                        forward_acceleration,
                        -min(
                            self.config.gate_brake_accel_mps2,
                            max(0.2, self.config.kv_xy * forward_velocity),
                        ),
                    )
                else:
                    forward_acceleration = min(0.0, forward_acceleration)
                acceleration = _add_scaled(
                    acceleration,
                    gate.normal,
                    forward_acceleration - _dot(acceleration, gate.normal),
                )
                self.braking_active = True

        acceleration = _clip_vector(acceleration, self.config.max_horizontal_accel_mps2)
        heading_forward = (math.cos(state.yaw), math.sin(state.yaw), 0.0)
        heading_left = (-math.sin(state.yaw), math.cos(state.yaw), 0.0)
        accel_forward = _dot(acceleration, heading_forward)
        accel_left = _dot(acceleration, heading_left)
        pitch_angle = math.atan2(accel_forward, 9.81)
        roll_angle = -math.atan2(accel_left, 9.81)
        pitch_angle = max(-self.config.max_tilt_rad, min(self.config.max_tilt_rad, pitch_angle))
        roll_angle = max(-self.config.max_tilt_rad, min(self.config.max_tilt_rad, roll_angle))
        pitch = max(
            -self.config.max_horizontal_stick,
            min(
                self.config.max_horizontal_stick,
                pitch_angle / self.config.stick_angle_rad_per_unit,
            ),
        )
        roll = max(
            -self.config.max_horizontal_stick,
            min(
                self.config.max_horizontal_stick,
                roll_angle / self.config.stick_angle_rad_per_unit,
            ),
        )
        yaw_error = wrap_to_pi(yaw_setpoint - state.yaw)
        yaw = -self.config.yaw_kp * yaw_error + self.config.yaw_rate_damping * state.yaw_rate
        yaw = max(-self.config.max_yaw_stick, min(self.config.max_yaw_stick, yaw))
        throttle = (
            self.config.hover_rc_trim
            + self.config.kp_altitude * (altitude_setpoint - state.position[2])
            - self.config.kd_altitude * state.velocity[2]
        )
        throttle = max(self.config.throttle_min, min(self.config.throttle_max, throttle))
        return SemanticControl(
            roll=roll,
            pitch=pitch,
            throttle=throttle,
            yaw=yaw,
            armed=True,
            angle_mode=True,
        )


class TruthGuidance:
    """Per-tick truth/gyro adapter; all mission and control logic is shared.

    Hold latches the converted gate_poses[0]; race selects next_gate_index.
    Rejected samples retain E's unusual but qualified feedback rule: use current
    truth when present, otherwise the last accepted pose/velocity/yaw, always
    with CURRENT valid gyro (or zero for any malformed gyro). NavState|None alone
    cannot carry that current rate when truth is missing. reject_update supplies
    generic feedback without accepting it as a new last-valid fault snapshot.
    """

    def __init__(self, config: TruthGuidanceConfig | None = None):
        self.controller = MissionController(config)
        # Owned callback arrays, not immutable guidance objects. Only the
        # reduced-rate host calls the fast guard; full-rate updates are unchanged.
        self._last_fast_truth = None

    def fast_update_required(self, world_pos, world_vel, gyro, *, last_gate_passed=-1) -> bool:
        """Check invalid truth/gyro and crossing at physics rate without PD work.

        On rejection, materialize the previous healthy physics sample so the
        latched fault target and current-gyro fallback do not become stale since
        the last guidance frame. The caller must run the normal adapter now and
        every FAULT tick, through the original one-tick command latch.
        Bridge/motor health is intentionally not a new controller input.
        """
        if self.phase is GuidancePhase.FAULT:
            return True
        try:
            valid = (
                len(world_pos) >= 7
                and len(world_vel) >= 6
                and all(math.isfinite(float(value)) for value in world_pos[:7])
                and all(math.isfinite(float(value)) for value in world_vel[3:6])
                and math.hypot(*world_pos[:4]) > 1.0e-12
                and math.isfinite(math.hypot(*world_pos[:4]))
                and getattr(gyro, "shape", None) == (3,)
                and all(math.isfinite(float(value)) for value in gyro)
            )
        except (TypeError, ValueError, IndexError):
            valid = False
        previous = self._last_fast_truth
        if not valid:
            if previous is not None:
                pos, vel, rate = previous
                truth = TruthState(tuple(pos[4:7]), tuple(vel[3:6]), tuple(pos[:4]))
                self.controller._last_valid_state = NavState(
                    truth.position_enu,
                    truth.velocity_enu,
                    _yaw_from_xyzw(truth.orientation_xyzw),
                    float(rate[2]),
                )
            return True

        self._last_fast_truth = (world_pos, world_vel, gyro)
        if self.config.profile == "hold" and last_gate_passed >= 0:
            return True
        gate = self.controller.gate_target
        if gate is not None and previous is not None:
            previous_x = gate.to_local(previous[0][4:7])[0]
            current_x = gate.to_local(world_pos[4:7])[0]
            if self.controller._crossed_forward_plane(previous_x, current_x) and (
                self.config.profile == "hold"
                or self.phase not in (GuidancePhase.COMMIT, GuidancePhase.FINISH)
            ):
                # The normal controller, not this guard, owns fault ingress and
                # its current-state target. Supply the consecutive physics plane
                # sample so even a brief out-and-back crossing cannot be hidden.
                self.controller._previous_gate_local_x = previous_x
                return True
        return False

    @property
    def config(self) -> TruthGuidanceConfig:
        return self.controller.config

    @property
    def phase(self) -> GuidancePhase:
        return self.controller.phase

    @property
    def phase_code(self) -> int:
        return self.controller.phase_code

    @property
    def phase_started_at(self) -> float | None:
        return self.controller.phase_started_at

    @property
    def failure_reason(self) -> str | None:
        return self.controller.failure_reason

    @property
    def braking_active(self) -> bool:
        return self.controller.braking_active

    @property
    def target_enu(self) -> Vec3 | None:
        return self.controller.target

    @staticmethod
    def _valid_sensor_rate(update: TruthGuidanceUpdate) -> bool:
        gyro = update.gyro
        return bool(
            getattr(gyro, "shape", None) == (3,)
            and all(math.isfinite(float(value)) for value in gyro)
        )

    def update(self, update: TruthGuidanceUpdate) -> SemanticControl:
        valid_rate = self._valid_sensor_rate(update)
        yaw_rate = float(update.gyro[2]) if valid_rate else 0.0
        truth = update.truth_state
        if truth is not None:
            nav = NavState(
                truth.position_enu,
                truth.velocity_enu,
                _yaw_from_xyzw(truth.orientation_xyzw),
                yaw_rate,
            )
        else:
            previous = self.controller.last_valid_nav
            nav = replace(previous, yaw_rate=yaw_rate) if previous is not None else None
        if truth is None or not valid_rate:
            return self.controller.reject_update(update.sim_time, "invalid_truth", nav)

        gate = self.controller.gate_target
        if self.config.profile == "race":
            selected = next(
                (pose for pose in update.gate_poses if pose.index == update.next_gate_index), None
            )
        else:
            selected = update.gate_poses[0] if gate is None and update.gate_poses else None
        if selected is not None:
            gate = GateTarget(
                selected.index,
                selected.center_enu,
                selected.yaw_rad,
                selected.inner_size_m,
                TrackState.TRACKING,
                0.0,
            )
        elif self.config.profile == "race":
            gate = None
        return self.controller.update(
            update.sim_time,
            nav,
            gate,
            last_gate_passed=update.last_gate_passed,
            next_gate_index=update.next_gate_index,
            gate_count=update.gate_count,
        )


__all__ = [
    "GUIDANCE_PHASE_NAMES",
    "GateTarget",
    "GuidancePhase",
    "MissionController",
    "NavState",
    "TrackState",
    "TruthGuidance",
    "TruthGuidanceConfig",
    "wrap_to_pi",
]
