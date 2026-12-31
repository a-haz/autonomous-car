"""Simulated IMU for the bicycle twin. Pure Python + numpy, no ROS.

SimImu adds noise to the true motion of one twin step (SimTwin.step_accel and
SimTwin.step_yaw_rate). Noise model, the one autocar_loc.ekf documents and
assumes, white and independent per sample:

    gyro z           sigma_gyro = SIGMA_GYRO = 0.005 rad/s
                     gyro_bias = GYRO_BIAS_TRUE = 0.01 rad/s, constant
    accelerometer x  sigma_accel = SIGMA_ACCEL = 0.05 m/s^2, no bias, because
                     the filter has no accelerometer bias state

The filter takes the sigmas per 50 Hz sample, so one sample per 50 Hz twin step
matches it. At another twin rate they stay per sample and no longer match.

The sensor sits at base_link and is aligned with it: no lever arm, no mounting
error, no scale factor, no bias drift. The other four axes are not modelled.

The stream is default_rng(SEED_OFFSET + seed), gyro before accelerometer. The
IMU made up by the integration tests used the same stream. The offset keeps it
apart from the one SimGnss draws from default_rng(seed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from autocar_loc.ekf import GYRO_BIAS_TRUE, SIGMA_ACCEL, SIGMA_GYRO

SEED_OFFSET = 1000


@dataclass(frozen=True)
class ImuSample:
    stamp_ns: int
    gyro_z: float  # rad/s
    accel_x: float  # m/s^2


class SimImu:
    def __init__(self, seed: int = 0, sigma_gyro: float = SIGMA_GYRO, gyro_bias: float = GYRO_BIAS_TRUE,
                 sigma_accel: float = SIGMA_ACCEL) -> None:
        for name, sigma in (("sigma_gyro", sigma_gyro), ("sigma_accel", sigma_accel)):
            if not (math.isfinite(sigma) and sigma >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {sigma}")
        if not math.isfinite(gyro_bias):
            raise ValueError(f"gyro_bias must be finite, got {gyro_bias}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        self.seed = seed
        self.sigma_gyro, self.gyro_bias, self.sigma_accel = sigma_gyro, gyro_bias, sigma_accel
        self.reset()

    def reset(self) -> None:
        """Start a new episode: same noise sequence again."""
        self._rng = np.random.default_rng(SEED_OFFSET + self.seed)
        self._last_ns: int | None = None

    def step(self, stamp_ns: int, yaw_rate: float, accel: float) -> ImuSample:
        """One sample from the true yaw rate and longitudinal acceleration of the step ending at stamp_ns.

        A stamp earlier than the previous one is a sim restart and resets the producer.
        """
        if not (math.isfinite(yaw_rate) and math.isfinite(accel)):
            raise ValueError(f"motion must be finite, got ({yaw_rate}, {accel})")
        if self._last_ns is not None and stamp_ns < self._last_ns:
            self.reset()
        self._last_ns = stamp_ns
        n = self._rng.standard_normal(2)
        return ImuSample(stamp_ns, yaw_rate + self.gyro_bias + self.sigma_gyro * float(n[0]),
                         accel + self.sigma_accel * float(n[1]))
