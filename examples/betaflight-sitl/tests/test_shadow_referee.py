"""Truth comparison for the shadow navigator observer."""

import math

import numpy as np
import pytest
from guidance import GuidancePhase
from navigation import GateEstimate, NavEstimate, TrackCode
from shadow_referee import ShadowReferee

_CENTER = (10.0, 0.0, 1.8)


def _estimate(position, velocity, quaternion, *, track=TrackCode.TRACKING, ready=True):
    gate = GateEstimate(
        0,
        np.array(_CENTER, dtype=np.float64),
        0.0,
        track,
        1.0,
        0.2,
        0.01,
        1.0,
        0,
        False,
    )
    return NavEstimate(
        1.0,
        ready,
        np.array(position, dtype=np.float64),
        np.array(velocity, dtype=np.float64),
        np.array(quaternion, dtype=np.float64),
        0.0,
        np.zeros(3),
        0.5,
        gate,
        0,
        np.array([0.0, 0.0, 4.0, 1.0]),
    )


def _pose(position, quaternion):
    return np.array([*quaternion, *position], dtype=np.float64)


def _velocity(linear):
    return np.array([0.0, 0.0, 0.0, *linear], dtype=np.float64)


def _yaw(angle: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)])


def test_matching_body_frame_under_a_shared_yaw_passes() -> None:
    yaw = _yaw(math.pi / 2.0)
    position = (6.0, 0.0, 1.8)
    referee = ShadowReferee({0: _CENTER})
    referee.observe(
        GuidancePhase.HOLD,
        _estimate(position, (0.0, 0.2, 0.0), yaw),
        _pose(position, yaw),
        _velocity((0.0, 0.2, 0.0)),
    )
    result = referee.result()

    assert result.samples == 1
    assert result.position_rms_m == pytest.approx(0.0, abs=1e-9)
    assert result.velocity_rms_mps == pytest.approx(0.0, abs=1e-9)
    assert result.passed
    assert result.format().startswith("[J-SHADOW] status=PASS")


def test_rms_uses_only_acquire_and_hold_and_includes_the_limits() -> None:
    identity = _yaw(0.0)
    position = (6.0, 0.0, 1.8)
    referee = ShadowReferee({0: _CENTER})
    referee.observe(
        GuidancePhase.ARM,
        _estimate((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), identity),
        _pose(position, identity),
        _velocity((0.0, 0.0, 0.0)),
    )
    referee.observe(
        GuidancePhase.HOLD,
        _estimate((6.15, 0.0, 1.8), (0.10, 0.0, 0.0), identity),
        _pose(position, identity),
        _velocity((0.0, 0.0, 0.0)),
    )
    result = referee.result()

    assert result.samples == 1
    assert result.position_rms_m == pytest.approx(0.15)
    assert result.velocity_rms_mps == pytest.approx(0.10)
    assert result.passed
    assert result.tracking_fraction == pytest.approx(1.0)


def test_position_or_velocity_outside_the_bound_fails() -> None:
    identity = _yaw(0.0)
    position = (6.0, 0.0, 1.8)
    referee = ShadowReferee({0: _CENTER})
    referee.observe(
        GuidancePhase.HOLD,
        _estimate((6.16, 0.0, 1.8), (0.0, 0.0, 0.0), identity),
        _pose(position, identity),
        _velocity((0.0, 0.0, 0.0)),
    )
    result = referee.result()

    assert not result.passed
    assert result.exit_code == 1
    assert "status=FAIL" in result.format()


def test_zero_samples_fail() -> None:
    result = ShadowReferee({0: _CENTER}).result()

    assert result.samples == 0
    assert not result.passed
    assert "rel_pos_rms=na" in result.format()
    assert "rel_vel_rms=na" in result.format()
    assert result.format().endswith("lost=false")
