"""Bicycle twin on a clock. Pure Python, no ROS.

SimTwin steps BicycleBackend at a fixed rate and tells the caller which stamp
the pose belongs to. The step is always 1 / rate_hz, whatever the caller's
timer does: advance_to() runs as many whole steps as the clock moved, rounded
to the nearest, so a late timer or a /clock coarser than the step does not slow
the car down.

A command is held until the next one, as in BicycleBackend. There is no command
timeout: the command gate owns staleness.

step_accel and step_yaw_rate are the true motion that a simulated IMU reads
(imu_sim.py): what the bicycle step applied, averaged over the steps of the last
advance_to() that moved stamp_ns. Both are 0 when that call ran no step, because
the car did not move. yaw_rate is a different value, the one at the end of the step.
"""
from __future__ import annotations

import math
from dataclasses import replace

from autocar_ctrl.bicycle import BicycleParams, BicycleState
from autocar_vehicle_interface.bicycle import BicycleBackend

RATE_HZ = 50.0  # /vehicle/wheel_odom in the docs/design.md topic graph
MAX_GAP_S = 1.0  # a longer clock gap is a pause or a clock step, not driving time


class SimTwin:
    def __init__(self, start: BicycleState | None = None, params: BicycleParams | None = None,
                 rate_hz: float = RATE_HZ) -> None:
        start = start if start is not None else BicycleState()
        if not all(map(math.isfinite, (start.x, start.y, start.yaw, start.v))):
            raise ValueError(f"start state must be finite, got {start}")
        if not (math.isfinite(rate_hz) and rate_hz > 0.0):
            raise ValueError(f"rate_hz must be finite and > 0, got {rate_hz}")
        self._start, self._params = replace(start), params
        self._period_ns = round(1e9 / rate_hz)
        self.reset()

    def reset(self) -> None:
        """Start a new episode: start state, zero command, clock grid from the next stamp."""
        self._backend = BicycleBackend(replace(self._start), self._params)
        self.stamp_ns: int | None = None  # time of the current state
        self.step_accel = 0.0  # m/s^2, after the acceleration and speed limits
        self.step_yaw_rate = 0.0  # rad/s

    @property
    def state(self) -> BicycleState:
        return self._backend.state

    @property
    def yaw_rate(self) -> float:
        return self._backend.yaw_rate

    @property
    def steer_rad(self) -> float:
        """Commanded steer after the plant limit, the angle VehicleState reports."""
        return self._backend.applied_delta

    @property
    def accel_mps2(self) -> float:
        """Last commanded accel before the plant limits; step_accel is what was applied."""
        return self._backend.accel

    def set_command(self, steer_rad: float, accel_mps2: float) -> bool:
        """Command for the steps from here on. A non-finite one is refused and the old one stays."""
        if not (math.isfinite(steer_rad) and math.isfinite(accel_mps2)):
            return False
        self._backend.set_command(steer_rad, accel_mps2)
        return True

    def advance_to(self, now_ns: int) -> bool:
        """Run the steps due at now_ns. True when stamp_ns moved, so there is a pose to publish.

        The first call only fixes the clock grid. So does a gap over MAX_GAP_S or
        a clock that went back: the car stays where it is.
        """
        due = 0
        if self.stamp_ns is not None:
            due = (now_ns - self.stamp_ns + self._period_ns // 2) // self._period_ns
            if due == 0:
                return False
        if self.stamp_ns is None or due < 0 or due * self._period_ns > MAX_GAP_S * 1e9:
            self.stamp_ns = now_ns
            self.step_accel = self.step_yaw_rate = 0.0
            return True
        dt, v0, yaw_rate_sum = self._period_ns / 1e9, self.state.v, 0.0
        for _ in range(due):
            yaw_rate_sum += self.yaw_rate  # the step turns at the speed it starts with
            self._backend.step(dt)
        self.step_accel = (self.state.v - v0) / (due * dt)
        self.step_yaw_rate = yaw_rate_sum / due
        self.stamp_ns += due * self._period_ns
        return True
