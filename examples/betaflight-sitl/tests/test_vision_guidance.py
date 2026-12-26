"""Closed-loop vision adapter: no truth, 500 Hz commands, and detector loss."""

import numpy as np
import pytest
from controls import GuidanceUpdate, TruthGuidanceUpdate
from guidance import GuidancePhase, TruthGuidanceConfig
from nav_trajectory import straight_run
from navigation import GateEstimate, NavEstimate, TrackCode
from vision_guidance import VisionGuidance, VisionPipeline

_DT = 1.0 / 8000.0


def _estimate(
    time: float,
    *,
    ready: bool,
    track: TrackCode = TrackCode.TRACKING,
    position=(0.0, 0.0, 0.1),
) -> NavEstimate:
    gate = None
    if ready:
        gate = GateEstimate(
            0,
            np.array([10.0, 0.0, 1.8]),
            0.0,
            track,
            time,
            0.2,
            0.01,
            1.0,
            0,
            False,
        )
    return NavEstimate(
        time,
        ready,
        np.array(position, dtype=np.float64),
        np.zeros(3),
        np.array([0.0, 0.0, 0.0, 1.0]),
        0.0,
        np.zeros(3),
        1.0,
        gate,
        0,
        np.array([0.0, 0.0, -1.0, 0.0]),
    )


class _ScriptNavigator:
    def __init__(self, ready_at: int) -> None:
        self.ready_at = ready_at
        self.calls = 0
        self.next = None

    def step(self, sim_time, gyro, specific_force, **kwargs):
        track = TrackCode.TRACKING
        position = (0.0, 0.0, 0.1)
        if self.next is not None:
            track, position = self.next
        ready = self.calls >= self.ready_at
        estimate = _estimate(float(sim_time), ready=ready, track=track, position=position)
        self.calls += 1
        return estimate

    def due_telemetry(self, sim_time):
        return None


class _QueueDetector:
    def __init__(self) -> None:
        self.pending: list = []

    def detect(self, frame, frame_time, inner_size):
        return self.pending.pop(0)


def _tick(index: int, sim_time: float, *, fresh: bool = False) -> GuidanceUpdate:
    return GuidanceUpdate(
        sim_time=sim_time,
        tick=index,
        gyro=np.zeros(3),
        accel=np.array([0.0, 0.0, 9.81]),
        frame=np.zeros((2, 2, 4), dtype=np.uint8) if fresh else None,
        frame_time=sim_time if fresh else None,
        frame_fresh=fresh,
        gate_inner_size=2.5,
        gate_count=1,
        next_gate_index=0,
    )


def test_vision_update_has_no_truth_and_rejects_a_truth_update() -> None:
    update = _tick(0, 0.0)
    assert "truth_state" not in update.__dataclass_fields__
    assert "gate_poses" not in update.__dataclass_fields__
    guidance = VisionGuidance(
        pipeline=VisionPipeline(_ScriptNavigator(0), _QueueDetector(), block_ticks=1)
    )
    with pytest.raises(TypeError, match="truth"):
        guidance.update(
            TruthGuidanceUpdate(
                sim_time=0.0,
                tick=0,
                gyro=np.zeros(3),
                accel=np.array([0.0, 0.0, 9.81]),
                truth_state=None,
                gate_poses=(),
            )
        )


def test_arming_waits_for_a_ready_track_and_on_pad_clears_at_the_request() -> None:
    guidance = VisionGuidance(
        pipeline=VisionPipeline(_ScriptNavigator(1), _QueueDetector(), block_ticks=1)
    )
    first = guidance.update(_tick(0, 0.0))
    assert not first.armed
    assert guidance.controller.on_pad
    assert guidance.phase is GuidancePhase.ARM

    settling = guidance.update(_tick(1, 4.5))
    assert not settling.armed
    assert guidance.controller.on_pad
    armed = guidance.update(_tick(2, 5.0))
    assert armed.armed
    assert not guidance.controller.on_pad
    assert guidance.tracking
    assert guidance.phase is GuidancePhase.ARM


def test_controller_steps_once_per_sixteen_ticks_and_holds_the_command() -> None:
    guidance = VisionGuidance(
        pipeline=VisionPipeline(_ScriptNavigator(0), _QueueDetector(), block_ticks=16)
    )
    calls = []
    original = guidance.controller.update

    def _counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    guidance.controller.update = _counted
    held = None
    for tick in range(32):
        command = guidance.update(_tick(tick, 5.0 + tick * _DT))
        if tick < 15:
            assert not command.armed
            assert calls == []
        elif tick == 15:
            held = command
            assert len(calls) == 1
        elif tick < 31:
            assert command == held
            assert len(calls) == 1
    assert len(calls) == 2


def test_acquire_waits_then_faults_and_lost_disarms_on_the_pad() -> None:
    navigator = _ScriptNavigator(0)
    guidance = VisionGuidance(pipeline=VisionPipeline(navigator, _QueueDetector(), block_ticks=1))
    schedule = [
        (0.0, TrackCode.TRACKING, (0.0, 0.0, 0.1)),
        (0.5, TrackCode.TRACKING, (0.0, 0.0, 0.1)),
        (5.0, TrackCode.TRACKING, (0.0, 0.0, 0.1)),
        (5.6, TrackCode.TRACKING, (0.0, 0.0, 0.1)),
        (6.0, TrackCode.TRACKING, (0.0, 0.0, 1.8)),
        (6.5, TrackCode.TRACKING, (0.0, 0.0, 1.8)),
        (7.0, TrackCode.TRACKING, (0.0, 0.0, 1.8)),
        (7.75, TrackCode.TRACKING, (0.0, 0.0, 1.8)),
        (8.0, TrackCode.COASTING, (6.0, 0.0, 1.8)),
        (10.9, TrackCode.COASTING, (6.0, 0.0, 1.8)),
    ]
    for index, (stamp, track, position) in enumerate(schedule):
        navigator.next = (track, position)
        guidance.update(_tick(index, stamp))
    assert guidance.phase is GuidancePhase.ACQUIRE

    navigator.next = (TrackCode.COASTING, (6.0, 0.0, 1.8))
    faulted = guidance.update(_tick(len(schedule), 11.0))
    assert guidance.phase is GuidancePhase.FAULT
    assert guidance.failure_reason == "track_timeout"
    assert faulted.armed

    lost = VisionGuidance(
        pipeline=VisionPipeline(_PlacedNavigator(), _QueueDetector(), block_ticks=1)
    )
    for index, stamp in enumerate((0.0, 0.5, 5.0, 5.6)):
        lost.update(_tick(index, stamp))
    assert lost.phase is GuidancePhase.TAKEOFF
    lost.pipeline.navigator.track = TrackCode.LOST
    descending = lost.update(_tick(4, 5.7))
    assert lost.phase is GuidancePhase.FAULT
    assert lost.failure_reason == "lost_track"
    assert descending.armed
    lost.pipeline.navigator.track = TrackCode.LOST
    lost.update(_tick(5, 5.7))
    disarmed = lost.update(_tick(6, 6.2))
    assert not disarmed.armed
    assert lost.controller.on_pad


class _PlacedNavigator:
    """Ready tracking at the pad, then a lost track on request."""

    def __init__(self) -> None:
        self.track = TrackCode.TRACKING

    def step(self, sim_time, gyro, specific_force, **kwargs):
        return _estimate(float(sim_time), ready=True, track=self.track)

    def due_telemetry(self, sim_time):
        return None


def test_frame_dropout_coasts_then_lost_then_faults() -> None:
    traj = straight_run(duration_s=6.0, speed_mps=0.0, rest_s=6.0, seed=7)
    detector = _QueueDetector()
    pipeline = VisionPipeline(detector=detector, block_ticks=1)
    guidance = VisionGuidance(TruthGuidanceConfig.for_course("single"), pipeline)
    saw_tracking = False
    saw_coast = False
    saw_lost = False
    for index, stamp in enumerate(traj.time):
        candidate = traj.candidates[index] if float(stamp) < 2.5 else None
        fresh = candidate is not None
        if fresh:
            detector.pending.append((candidate,))
        guidance.update(
            GuidanceUpdate(
                sim_time=float(stamp),
                tick=index,
                gyro=np.asarray(traj.gyro[index], dtype=np.float64),
                accel=np.asarray(traj.specific_force[index], dtype=np.float64),
                barometer=float(traj.barometer[index]),
                barometer_fresh=True,
                magnetometer=np.asarray(traj.magnetometer[index], dtype=np.float64),
                magnetometer_fresh=True,
                frame=np.zeros((2, 2, 4), dtype=np.uint8) if fresh else None,
                frame_time=float(stamp) if fresh else None,
                frame_fresh=fresh,
                gate_inner_size=2.5,
                gate_count=1,
                next_gate_index=0,
            )
        )
        step = guidance.last_step
        gate = None if step is None or step.estimate is None else step.estimate.gate
        if gate is None:
            continue
        saw_tracking = saw_tracking or gate.track is TrackCode.TRACKING
        saw_coast = saw_coast or (saw_tracking and gate.track is TrackCode.COASTING)
        saw_lost = saw_lost or (saw_coast and gate.track is TrackCode.LOST)

    assert saw_tracking
    assert saw_coast
    assert saw_lost
    assert guidance.phase is GuidancePhase.FAULT
    assert guidance.failure_reason == "lost_track"
