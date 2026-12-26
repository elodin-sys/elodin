"""Vision pipeline and the closed-loop adapter for Package J.

The pipeline accumulates every IMU sample, runs the detector only on a fresh
frame, and steps the navigator on each completed 16-tick block (500 Hz at the
8 kHz default). ``VisionGuidance`` fills the shared mission controller from
that estimate. Neither type accepts truth.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from controls import (
    GuidanceUpdate,
    SemanticControl,
    TruthGuidanceUpdate,
)
from gate_detector import GateDetector, detect_fresh
from guidance import GateTarget, MissionController, NavState, TrackState, TruthGuidanceConfig
from imu_blocks import ImuBlockMean
from navigation import GateNavigator, NavEstimate, TrackCode
from vision import GateCandidate

_INVALID_DETECTION = np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class PipelineStep:
    """One physics tick of the vision pipeline."""

    estimate: NavEstimate | None
    gate_det: np.ndarray | None
    telemetry: dict[str, np.ndarray] | None
    step_compute_us: float


class VisionPipeline:
    """Shadow or closed-loop perception. It never reads truth or writes RC."""

    def __init__(
        self,
        navigator: GateNavigator | None = None,
        detector: GateDetector | None = None,
        *,
        block_ticks: int = 16,
    ) -> None:
        self.navigator = GateNavigator() if navigator is None else navigator
        self.detector = GateDetector() if detector is None else detector
        self._blocks = ImuBlockMean(block_ticks)
        self._queued: list[GateCandidate] = []
        self._frame_pending = False
        self._barometer: float | None = None
        self._magnetometer: np.ndarray | None = None
        self._detect_s = 0.0
        self._compute_sum_us = 0.0
        self._compute_count = 0
        self._compute_max_us = 0.0

    @property
    def mean_step_us(self) -> float:
        if self._compute_count == 0:
            return 0.0
        return self._compute_sum_us / self._compute_count

    @property
    def max_step_us(self) -> float:
        return self._compute_max_us

    def observe(self, update: GuidanceUpdate, *, on_pad: bool) -> PipelineStep:
        if isinstance(update, TruthGuidanceUpdate):
            raise TypeError("vision pipeline cannot accept a truth update")
        if update.barometer_fresh and update.barometer is not None:
            self._barometer = float(update.barometer)
        if update.magnetometer_fresh and update.magnetometer is not None:
            self._magnetometer = np.array(update.magnetometer, dtype=np.float64, copy=True)
        started = time.perf_counter()
        if update.frame_fresh:
            self._queued.extend(detect_fresh(self.detector, update))
            self._frame_pending = True
        detect_s = time.perf_counter() - started
        self._detect_s += detect_s
        means = self._blocks.push(update.tick, update.gyro, update.accel)
        if means is None:
            return PipelineStep(None, None, None, 0.0)
        gyro, accel = means
        consumed_frame = self._frame_pending
        candidates = tuple(self._queued)
        self._queued.clear()
        self._frame_pending = False
        nav_started = time.perf_counter()
        index = 0 if update.next_gate_index is None else int(update.next_gate_index)
        estimate = self.navigator.step(
            float(update.sim_time),
            gyro,
            accel,
            barometer=self._barometer,
            magnetometer=self._magnetometer,
            candidates=candidates,
            on_pad=on_pad,
            next_gate_index=index,
        )
        step_us = (self._detect_s + (time.perf_counter() - nav_started)) * 1.0e6
        self._detect_s = 0.0
        self._compute_sum_us += step_us
        self._compute_count += 1
        self._compute_max_us = max(self._compute_max_us, step_us)
        telemetry = self.navigator.due_telemetry(float(update.sim_time))
        if telemetry is not None:
            telemetry["drone.nav_diag"][4] = step_us
        if not consumed_frame:
            gate_det = None
        elif candidates:
            gate_det = estimate.detection.copy()
        else:
            gate_det = _INVALID_DETECTION.copy()
        return PipelineStep(estimate, gate_det, telemetry, step_us)


class VisionGuidance:
    """500 Hz mission adapter. Commands are held between navigator steps."""

    def __init__(
        self,
        config: TruthGuidanceConfig | None = None,
        pipeline: VisionPipeline | None = None,
    ) -> None:
        self.controller = MissionController(config, vision=True)
        self.pipeline = VisionPipeline() if pipeline is None else pipeline
        self._command = SemanticControl.safe()
        self._tracking = False
        self.last_step: PipelineStep | None = None

    @property
    def config(self) -> TruthGuidanceConfig:
        return self.controller.config

    @property
    def phase(self):
        return self.controller.phase

    @property
    def phase_code(self) -> int:
        return self.controller.phase_code

    @property
    def failure_reason(self) -> str | None:
        return self.controller.failure_reason

    @property
    def tracking(self) -> bool:
        return self._tracking

    def update(self, update: GuidanceUpdate) -> SemanticControl:
        if isinstance(update, TruthGuidanceUpdate):
            raise TypeError("vision guidance cannot accept a truth update")
        step = self.pipeline.observe(update, on_pad=self.controller.on_pad)
        self.last_step = step
        if step.estimate is None:
            return self._command
        if not step.estimate.ready:
            self._tracking = False
            self._command = SemanticControl.safe()
            return self._command
        gate = step.estimate.gate
        self._tracking = gate is not None and gate.track is TrackCode.TRACKING
        self._command = self.controller.update(
            float(update.sim_time),
            _nav_state(step.estimate),
            _gate_target(step.estimate, update.gate_inner_size),
            last_gate_passed=update.last_gate_passed,
            next_gate_index=update.next_gate_index,
            gate_count=update.gate_count,
        )
        return self._command


def _nav_state(estimate: NavEstimate) -> NavState:
    return NavState(
        tuple(float(value) for value in estimate.position),
        tuple(float(value) for value in estimate.velocity),
        _yaw(estimate.q_lb),
        float(estimate.yaw_rate),
    )


def _gate_target(estimate: NavEstimate, inner_size: float | None) -> GateTarget | None:
    gate = estimate.gate
    if gate is None or gate.track is TrackCode.EMPTY or inner_size is None:
        return None
    if gate.last_update_time is None:
        age = 0.0
    else:
        age = max(0.0, float(estimate.time) - float(gate.last_update_time))
    return GateTarget(
        int(gate.index),
        tuple(float(value) for value in gate.center),
        float(gate.yaw),
        float(inner_size),
        TrackState(int(gate.track)),
        age,
    )


def _yaw(quaternion: np.ndarray) -> float:
    x, y, z, w = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
