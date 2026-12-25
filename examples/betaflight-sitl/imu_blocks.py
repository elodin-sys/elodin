"""Interval-mean IMU blocks shared by live vision and replay.

A block is ``block_ticks`` consecutive physics ticks. The mean is stamped by the
caller at the last tick, which is the Package H recorder's rule, so a live run
and a replay of that run present the same samples to the navigator.
"""

from __future__ import annotations

import numpy as np


class ImuBlockMean:
    """Average gyro and specific force over complete, contiguous tick blocks."""

    def __init__(self, block_ticks: int) -> None:
        if isinstance(block_ticks, bool) or not isinstance(block_ticks, int) or block_ticks < 1:
            raise ValueError("IMU block length must be a positive integer")
        self.block_ticks = block_ticks
        self._gyro = np.zeros((block_ticks, 3), dtype=np.float64)
        self._accel = np.zeros((block_ticks, 3), dtype=np.float64)
        self._fill = 0
        self._origin: int | None = None

    def push(
        self, tick: int, gyro: np.ndarray, accel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return ``(gyro_mean, accel_mean)`` when a block completes, else ``None``.

        A gap in ``tick`` drops the partial block. Short vectors are ignored.
        """

        gyro_vec = np.asarray(gyro, dtype=np.float64).reshape(-1)
        accel_vec = np.asarray(accel, dtype=np.float64).reshape(-1)
        if gyro_vec.shape[0] < 3 or accel_vec.shape[0] < 3:
            return None
        if self._fill == 0:
            self._origin = int(tick)
        elif int(tick) != self._origin + self._fill:
            self._fill = 0
            self._origin = int(tick)
        self._gyro[self._fill] = gyro_vec[:3]
        self._accel[self._fill] = accel_vec[:3]
        self._fill += 1
        if self._fill < self.block_ticks:
            return None
        gyro_mean = self._gyro.mean(axis=0).copy()
        accel_mean = self._accel.mean(axis=0).copy()
        self._fill = 0
        self._origin = None
        return gyro_mean, accel_mean
