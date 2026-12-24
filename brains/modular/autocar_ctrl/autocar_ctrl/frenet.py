"""Closest-segment Frenet errors for the shared Stanley controller (PR-04).

Moved unchanged from autocar_plan.simple_planner so the shared controller
package autocar_ctrl does not depend on Brain A's autocar_plan (D20).
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from autocar_ctrl.bicycle import wrap


def closest_frenet(pose: tuple[float, float, float], traj: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """(e, theta_e, v_ref, path_yaw) from the closest trajectory segment.

    e is positive when the path is to the LEFT of the pose (StanleyPID sign).
    theta_e is path yaw minus vehicle yaw.
    """
    x, y, yaw = pose
    i = int(np.argmin(np.hypot(traj[:, 1] - x, traj[:, 2] - y)))
    best = None
    for j in (i - 1, i):
        if j < 0 or j + 1 >= len(traj):
            continue
        ax, ay, bx, by = traj[j, 1], traj[j, 2], traj[j + 1, 1], traj[j + 1, 2]
        sx, sy = bx - ax, by - ay
        seg2 = sx * sx + sy * sy
        u = 0.0 if seg2 < 1e-12 else min(1.0, max(0.0, ((x - ax) * sx + (y - ay) * sy) / seg2))
        px, py = ax + u * sx, ay + u * sy
        d = math.hypot(x - px, y - py)
        if best is None or d < best[0]:
            tyaw = traj[j, 3] + u * wrap(traj[j + 1, 3] - traj[j, 3])
            vref = traj[j, 4] + u * (traj[j + 1, 4] - traj[j, 4])
            best = (d, px, py, wrap(tyaw), vref)
    if best is None:
        tx, ty, tyaw, vref = traj[i, 1], traj[i, 2], traj[i, 3], traj[i, 4]
    else:
        _, tx, ty, tyaw, vref = best
    e = -math.sin(tyaw) * (tx - x) + math.cos(tyaw) * (ty - y)
    return e, wrap(tyaw - yaw), float(vref), float(tyaw)
