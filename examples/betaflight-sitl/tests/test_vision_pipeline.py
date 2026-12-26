"""Vision pipeline cadence, telemetry, and the shared IMU block averager."""

from pathlib import Path

import numpy as np
from controls import GuidanceUpdate
from gate_detector import GateDetector
from imu_blocks import ImuBlockMean
from navigation import GateNavigator
from replay import ReplayRecorder
from vision_guidance import VisionPipeline

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rendered_gate_frames.npz"
_DT = 1.0 / 8000.0


class _Detector:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, frame, frame_time, inner_size):
        self.calls += 1
        return ()


def _update(tick: int, *, fresh: bool = False) -> GuidanceUpdate:
    frame = np.zeros((4, 4, 4), dtype=np.uint8) if fresh else None
    return GuidanceUpdate(
        sim_time=tick * _DT,
        tick=tick,
        gyro=np.array([float(tick), 0.0, 0.0]),
        accel=np.array([0.0, float(tick), 9.0]),
        frame=frame,
        frame_time=tick * _DT if fresh else None,
        frame_fresh=fresh,
        gate_inner_size=2.5 if fresh else None,
    )


def test_block_means_match_the_replay_recorder(tmp_path) -> None:
    recorder = ReplayRecorder(
        directory=tmp_path,
        simulation_rate_hz=8000.0,
        block_ticks=4,
        frame_shape=(4, 4, 4),
        intrinsics={},
        mount_position_body=(0.0, 0.0, 0.0),
        tilt_deg=0.0,
        inner_size_m=2.5,
    )
    blocks = ImuBlockMean(4)
    means = []
    for tick in (0, 1, 2, 3, 6, 7, 8):
        gyro = np.array([float(tick), 0.0, 0.0])
        accel = np.array([0.0, float(tick), 9.0])
        recorder._push_imu(tick, tick / 8000.0, gyro, accel)
        completed = blocks.push(tick, gyro, accel)
        if completed is not None:
            means.append(completed)

    assert len(recorder._gyro_mean) == 1
    assert len(means) == 1
    assert np.allclose(means[0][0], recorder._gyro_mean[0])
    assert np.allclose(means[0][1], recorder._accel_mean[0])
    assert np.allclose(recorder._gyro_mean[0], [1.5, 0.0, 0.0])
    assert np.allclose(recorder._accel_mean[0], [0.0, 1.5, 9.0])


def test_detector_runs_only_on_fresh_frames_and_navigator_steps_every_block() -> None:
    detector = _Detector()
    navigator = GateNavigator()
    pipeline = VisionPipeline(navigator, detector, block_ticks=16)
    steps = []
    for tick in range(32):
        step = pipeline.observe(_update(tick, fresh=tick == 3), on_pad=True)
        if step.estimate is not None:
            steps.append(step)

    assert detector.calls == 1
    assert len(steps) == 2
    assert steps[0].gate_det is not None
    assert steps[0].gate_det[2] == -1.0
    assert steps[0].gate_det[3] == 0.0
    assert steps[1].gate_det is None


def test_telemetry_batch_shapes_and_sentinels() -> None:
    pipeline = VisionPipeline(block_ticks=16)
    batches = []
    for tick in range(16 * 20):
        step = pipeline.observe(_update(tick), on_pad=True)
        if step.telemetry is not None:
            batches.append(step.telemetry)

    assert len(batches) == 2
    batch = batches[0]
    assert batch["drone.nav_est"].shape == (10,)
    assert batch["drone.nav_gate"].shape == (6,)
    assert batch["drone.nav_diag"].shape == (5,)
    assert batch["drone.gate_det"].shape == (4,)
    assert batch["drone.gate_rel_est"].shape == (6,)
    assert batch["drone.gate_det"][2] == -1.0
    assert batch["drone.gate_det"][3] == 0.0
    assert batch["drone.nav_diag"][4] >= 0.0


def test_recorded_frames_produce_candidates_through_the_pipeline() -> None:
    data = np.load(_FIXTURE)
    found = []

    class _RecordingDetector(GateDetector):
        def detect(self, frame, frame_time, inner_size):
            candidates = super().detect(frame, frame_time, inner_size)
            found.append(len(candidates))
            return candidates

    pipeline = VisionPipeline(detector=_RecordingDetector(), block_ticks=1)
    frames = data["frames"]
    for index, frame in enumerate(frames):
        pipeline.observe(
            GuidanceUpdate(
                sim_time=float(index) * 0.002,
                tick=index,
                gyro=np.zeros(3),
                accel=np.array([0.0, 0.0, 9.81]),
                frame=frame,
                frame_time=float(index) * 0.002,
                frame_fresh=True,
                gate_inner_size=float(data["inner_size"]),
            ),
            on_pad=True,
        )

    assert len(found) == frames.shape[0]
    assert sum(count > 0 for count in found) / len(found) >= 0.90
