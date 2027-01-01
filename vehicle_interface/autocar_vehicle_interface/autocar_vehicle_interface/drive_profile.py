"""Open-loop steer and accel profiles for the bicycle sim. Pure Python + numpy, no ROS.

These are the command sequences the host integration tests already used for the
twin chain (test_sim_twin_node._script and the standstill zeros): from a stop,
accelerate at ACCEL_MPS2 up to V_MPS, then hold speed. Steer is zero on the
straight run, and atan(L_TWIN * kappa) from the figure-8 centerline curvature
at the planned distance on figure-8. Standstill is zero steer and zero accel
for the whole duration.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from autocar_ctrl.bicycle import L_TWIN
from autocar_vehicle_interface.sim_twin import RATE_HZ

DT = 1.0 / RATE_HZ
V_MPS = 5.0
ACCEL_MPS2 = 1.0
T_END = 30.0

STANDSTILL = "standstill"
STRAIGHT = "straight"
FIGURE8 = "figure8"
PROFILES = (STANDSTILL, STRAIGHT, FIGURE8)

DEFAULT_CENTERLINE = (
    Path(__file__).resolve().parents[3] / "maps" / "figure8_v0" / "centerline.csv"
)


def commands(
    profile: str,
    *,
    duration_s: float = T_END,
    dt: float = DT,
    v_mps: float = V_MPS,
    accel_mps2: float = ACCEL_MPS2,
    centerline: Path | None = None,
    wheelbase_m: float = L_TWIN,
) -> list[tuple[float, float]]:
    """(steer_rad, accel_mps2) samples at dt for duration_s. profile is one of PROFILES."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    if not (math.isfinite(duration_s) and duration_s >= 0.0):
        raise ValueError(f"duration_s must be finite and >= 0, got {duration_s}")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    n = round(duration_s / dt)
    if profile == STANDSTILL:
        return [(0.0, 0.0)] * n

    path = DEFAULT_CENTERLINE if centerline is None else Path(centerline)
    with path.open(encoding="utf-8") as f:
        cl = np.array([[float(r[k]) for k in ("x", "y", "curvature")] for r in csv.DictReader(f)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cl[:, 0]), np.diff(cl[:, 1])))])
    n_ramp = round(v_mps / accel_mps2 / dt)
    out: list[tuple[float, float]] = []
    dist = 0.0
    for k in range(n):
        kappa = float(np.interp(dist, s, cl[:, 2])) if profile == FIGURE8 else 0.0
        out.append((math.atan(wheelbase_m * kappa), accel_mps2 if k < n_ramp else 0.0))
        dist += min(k * dt * accel_mps2, v_mps) * dt
    return out
