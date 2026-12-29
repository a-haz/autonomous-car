"""Simulated GNSS receiver for the bicycle twin. Pure Python + numpy, no ROS.

SimGnss turns the true map pose (x, y) into WGS84 fixes about the map origin
returned by autocar_bringup.launch_contract.load_map_origin. The projection is
autocar_loc.geodesy, the module loc_node inverts fixes with.

Noise model, white and independent per axis and per fix:

    horizontal  sigma_h_m = SIGMA_GNSS_M = 0.30 m on x and on y, the value the
                EKF uses as its GNSS measurement noise (autocar_loc.ekf)
    vertical    sigma_v_m = SIGMA_V_M = 0.60 m on altitude about the origin
                altitude (the twin is planar). Assumed, not from a data sheet;
                nothing in this repository reads the altitude.

There is no bias, no time correlation and no lever arm: the pose passed in is
taken as the antenna position. The covariance is the noise actually added, in
the NavSatFix layout (3x3 ENU, row-major, m^2).

One fix is due per 1 / rate_hz, on a grid that starts at the first pose. It is
taken from the first pose at or after each grid time, so the pose input must
run at least at rate_hz.

Windows are [start_s, start_s + duration_s) on the clock of the stamps passed
to step(). A dropout produces no fix. A jump adds a fixed map offset and leaves
the covariance alone, because a spoofed or multipath fix does not announce
itself. Noise is drawn for every due fix, dropped or not, so runs with and
without a window see the same noise.

The older injections do not go through this producer. EkfLoc.estimate
(loc_drop, gnss_outage, gnss_jump) builds local (x, y) fixes from ground truth
inside the filter, from one random stream shared with its gyro, accelerometer
and odometry noise. Taking the GNSS draws out would change that stream and the
measured G2 numbers that rest on it. gnss_jump is also lateral to the filter
heading, which a receiver does not know. GtInsStub.inject_loc_drop has no fix
to replace: the stub passes the ground-truth pose through. The loc_drop
service of scenario_inject_node only sets a flag that no node reads yet. The
windows here are the equivalent for the live path (NavSatFix, loc_node,
EkfLoc.step_sensors), which none of those injections reach.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from autocar_loc.ekf import GNSS_RATE_HZ, SIGMA_GNSS_M
from autocar_loc.geodesy import xy_to_gnss

SIGMA_V_M = 0.60
GRID_TOL_NS = 1_000  # stamps rounded from float seconds may sit just before a grid time


class GeoOrigin(Protocol):
    """Shape of autocar_bringup.launch_contract.MapOrigin."""

    @property
    def lat_deg(self) -> float: ...
    @property
    def lon_deg(self) -> float: ...
    @property
    def alt_m(self) -> float: ...


@dataclass(frozen=True)
class TimeWindow:
    start_s: float
    duration_s: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_s):
            raise ValueError(f"window start_s must be finite, got {self.start_s}")
        if not (math.isfinite(self.duration_s) and self.duration_s > 0.0):
            raise ValueError(f"window duration_s must be > 0, got {self.duration_s}")

    def active(self, stamp_ns: int) -> bool:
        start_ns = round(self.start_s * 1e9)
        return start_ns <= stamp_ns < start_ns + round(self.duration_s * 1e9)


@dataclass(frozen=True)
class JumpWindow(TimeWindow):
    dx_m: float
    dy_m: float

    def __post_init__(self) -> None:
        TimeWindow.__post_init__(self)
        if not (math.isfinite(self.dx_m) and math.isfinite(self.dy_m)):
            raise ValueError(f"jump offset must be finite, got ({self.dx_m}, {self.dy_m})")


@dataclass(frozen=True)
class GnssFix:
    stamp_ns: int
    lat_deg: float
    lon_deg: float
    alt_m: float
    cov: tuple[float, ...]  # 3x3 ENU, row-major, m^2


class SimGnss:
    def __init__(self, origin: GeoOrigin, seed: int = 0, sigma_h_m: float = SIGMA_GNSS_M,
                 sigma_v_m: float = SIGMA_V_M, rate_hz: float = GNSS_RATE_HZ,
                 dropouts: Sequence[TimeWindow] = (), jumps: Sequence[JumpWindow] = ()) -> None:
        if not (abs(origin.lat_deg) < 90.0 and abs(origin.lon_deg) <= 180.0 and math.isfinite(origin.alt_m)):
            raise ValueError(f"map origin is unset or out of range: "
                             f"({origin.lat_deg}, {origin.lon_deg}, {origin.alt_m})")
        for name, sigma in (("sigma_h_m", sigma_h_m), ("sigma_v_m", sigma_v_m)):
            if not (math.isfinite(sigma) and sigma >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {sigma}")
        if not (math.isfinite(rate_hz) and rate_hz > 0.0):
            raise ValueError(f"rate_hz must be finite and > 0, got {rate_hz}")
        self.origin, self.seed = origin, seed
        self.sigma_h_m, self.sigma_v_m, self.rate_hz = sigma_h_m, sigma_v_m, rate_hz
        self.dropouts, self.jumps = tuple(dropouts), tuple(jumps)
        self._period_ns = round(1e9 / rate_hz)
        var_h, var_v = float(sigma_h_m) ** 2, float(sigma_v_m) ** 2
        self._cov = (var_h, 0.0, 0.0, 0.0, var_h, 0.0, 0.0, 0.0, var_v)
        self.reset()

    def reset(self) -> None:
        """Start a new episode: same noise sequence again, grid restarts at the next pose."""
        self._rng = np.random.default_rng(self.seed)
        self._t0_ns: int | None = None
        self._last_ns: int | None = None
        self._slot = -1

    def step(self, stamp_ns: int, x: float, y: float) -> GnssFix | None:
        """Feed the true map pose at stamp_ns. Returns a fix when one is due, else None.

        A stamp earlier than the previous one is a sim restart and resets the producer.
        """
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"pose must be finite, got ({x}, {y})")
        if self._last_ns is not None and stamp_ns < self._last_ns:
            self.reset()
        self._last_ns = stamp_ns
        if self._t0_ns is None:
            self._t0_ns = stamp_ns
        slot = (stamp_ns - self._t0_ns + GRID_TOL_NS) // self._period_ns
        if slot <= self._slot:
            return None
        self._slot = slot
        n = self._rng.standard_normal(3)
        if any(w.active(stamp_ns) for w in self.dropouts):
            return None
        x += self.sigma_h_m * float(n[0])
        y += self.sigma_h_m * float(n[1])
        for w in self.jumps:
            if w.active(stamp_ns):
                x += w.dx_m
                y += w.dy_m
        lat, lon = xy_to_gnss(x, y, self.origin.lat_deg, self.origin.lon_deg)
        return GnssFix(stamp_ns, lat, lon, self.origin.alt_m + self.sigma_v_m * float(n[2]), self._cov)
