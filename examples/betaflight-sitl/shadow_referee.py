"""Truth grader for the Package J shadow observer.

Compares the navigator's body-FLU relative gate estimate with the truth
body-frame relative pose during ACQUIRE and HOLD. The observer has no control
authority; this module is not on the guidance path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from guidance import GuidancePhase
from navigation import NavEstimate, TrackCode

_POSITION_LIMIT_M = 0.15
_VELOCITY_LIMIT_MPS = 0.10


@dataclass(frozen=True, slots=True)
class ShadowQualification:
    position_rms_m: float | None
    velocity_rms_mps: float | None
    samples: int
    tracking_fraction: float
    lost: bool

    @property
    def passed(self) -> bool:
        return (
            self.samples > 0
            and self.position_rms_m is not None
            and self.velocity_rms_mps is not None
            and self.position_rms_m <= _POSITION_LIMIT_M + 1.0e-12
            and self.velocity_rms_mps <= _VELOCITY_LIMIT_MPS + 1.0e-12
        )

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def format(self) -> str:
        position = "na" if self.position_rms_m is None else f"{self.position_rms_m:.6f}"
        velocity = "na" if self.velocity_rms_mps is None else f"{self.velocity_rms_mps:.6f}"
        return (
            f"[J-SHADOW] status={self.status} rel_pos_rms={position} "
            f"rel_vel_rms={velocity} samples={self.samples} "
            f"tracking_fraction={self.tracking_fraction:.6f} lost={str(self.lost).lower()}"
        )


class ShadowReferee:
    """Score navigator steps the mission controller would have used."""

    def __init__(self, gates: dict[int, tuple[float, float, float]]) -> None:
        centers = {}
        for index, center in gates.items():
            values = tuple(float(value) for value in center)
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or len(values) != 3
                or not all(math.isfinite(value) for value in values)
            ):
                raise ValueError("gates must map an index to three finite coordinates")
            centers[index] = np.array(values, dtype=np.float64)
        if not centers:
            raise ValueError("shadow grading needs at least one gate")
        self._centers = centers
        self._position_sq: list[float] = []
        self._velocity_sq: list[float] = []
        self._tracking = 0
        self._lost = False

    def observe(
        self,
        phase: GuidancePhase,
        estimate: NavEstimate,
        world_pos: np.ndarray,
        world_vel: np.ndarray,
    ) -> None:
        if phase not in (GuidancePhase.ACQUIRE, GuidancePhase.HOLD):
            return
        gate = estimate.gate
        if gate is None or gate.track is TrackCode.EMPTY or not estimate.ready:
            return
        pose = np.asarray(world_pos, dtype=np.float64).reshape(-1)
        velocity = np.asarray(world_vel, dtype=np.float64).reshape(-1)
        if pose.shape[0] < 7 or velocity.shape[0] < 6:
            return
        if not np.all(np.isfinite(pose[:7])) or not np.all(np.isfinite(velocity[3:6])):
            return
        center = self._centers.get(gate.index)
        if center is None:
            return
        rotation_bw = _body_from_world(pose[:4])
        truth_position = rotation_bw @ (center - pose[4:7])
        truth_velocity = -(rotation_bw @ velocity[3:6])
        relative = estimate.relative_body()
        self._position_sq.append(float(np.sum((relative[:3] - truth_position) ** 2)))
        self._velocity_sq.append(float(np.sum((relative[3:] - truth_velocity) ** 2)))
        if gate.track is TrackCode.TRACKING:
            self._tracking += 1
        if gate.track is TrackCode.LOST:
            self._lost = True

    def result(self) -> ShadowQualification:
        count = len(self._position_sq)
        if count == 0:
            return ShadowQualification(None, None, 0, 0.0, self._lost)
        return ShadowQualification(
            math.sqrt(sum(self._position_sq) / count),
            math.sqrt(sum(self._velocity_sq) / count),
            count,
            self._tracking / count,
            self._lost,
        )


def _body_from_world(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """Transpose of the scalar-last body-to-world rotation."""

    x, y, z, w = (float(value) for value in quaternion_xyzw)
    world_from_body = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return world_from_body.T
