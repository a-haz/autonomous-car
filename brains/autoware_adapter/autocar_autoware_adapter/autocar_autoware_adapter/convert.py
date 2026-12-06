"""Autoware trajectory and control converter for Brain B (PR-09a).

No Autoware fork and no Autoware runtime. Translates an upstream
autoware_planning_msgs/Trajectory into our autocar_msgs/Trajectory contract
(64 points every 0.1 s), and for adapter.mode:=control an
autoware_control_msgs/Control into a VehicleCommand. Messages are read by
attribute only, so plain Python objects shaped like the ROS messages work
and the unit tests need no ROS:

- TrajectoryPoint: time_from_start (builtin_interfaces/Duration with sec and
  nanosec, or a float in seconds), pose.position.x / .y, pose.orientation
  as a quaternion x, y, z, w, longitudinal_velocity_mps, acceleration_mps2.
- Control: lateral.steering_tire_angle, longitudinal.acceleration and
  longitudinal.velocity.

Changes from the design.md Reference Code sketch (section 4):
- yaw is interpolated wrap-safe: the input yaws are unwrapped along the
  trajectory before the linear interpolation and the result is wrapped back
  to [-pi, pi), so a path through +-pi does not swing through zero;
- every point also carries x_ego, y_ego, yaw_ego, the map point in the
  frame of the given localization pose (x, y, yaw) from /localization/pose,
  as the Boundary section asks;
- the output is resampled onto t = k * 0.1 s, k = 0..63: points past the
  Autoware horizon are trimmed, and grid times past it hold the last point
  (pad);
- degraded is set when the horizon (last time_from_start) is under
  MIN_HORIZON_S = 2.0 s, and fewer than 2 points or times that do not
  increase raise ValueError;
- N and DT are defined here (equal to autocar_plan.simple_planner N, DT and
  autocar_msgs Trajectory TRAJ_N, checked by a test) so the adapter package
  needs no new dependency.
Pure Python, no numpy.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

N = 64
DT = 0.1
MIN_HORIZON_S = 2.0
SOURCE = "B"
GEAR_DRIVE = 4  # autocar_msgs VehicleCommand GEAR_DRIVE
BLINKER_OFF = 0


def wrap(a: float) -> float:
    """Angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def duration_s(d: Any) -> float:
    """builtin_interfaces/Duration (sec, nanosec) or a number, in seconds."""
    if hasattr(d, "sec"):
        return float(d.sec) + 1e-9 * float(d.nanosec)
    return float(d)


def quat_yaw(q: Any) -> float:
    """Yaw of a geometry_msgs/Quaternion (x, y, z, w)."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _unwrap(yaws: list[float]) -> list[float]:
    out = [yaws[0]]
    for y in yaws[1:]:
        out.append(out[-1] + wrap(y - out[-1]))
    return out


def _interp(ts: list[float], vs: list[float], tq: float) -> float:
    if tq <= ts[0]:
        return vs[0]
    if tq >= ts[-1]:
        return vs[-1]
    lo, hi = 0, len(ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ts[mid] <= tq:
            lo = mid
        else:
            hi = mid
    u = (tq - ts[lo]) / (ts[hi] - ts[lo])
    return vs[lo] + u * (vs[hi] - vs[lo])


def map_to_ego(x: float, y: float, yaw: float, ego_pose: tuple[float, float, float]) -> tuple[float, float, float]:
    """Map-frame (x, y, yaw) into the frame of ego_pose = (x, y, yaw) in map."""
    ex, ey, eyaw = ego_pose
    c, s = math.cos(eyaw), math.sin(eyaw)
    dx, dy = x - ex, y - ey
    return c * dx + s * dy, -s * dx + c * dy, wrap(yaw - eyaw)


def autoware_to_autocar(points: Iterable[Any], stamp_s: float, ego_pose: tuple[float, float, float]) -> dict:
    """Autoware TrajectoryPoints (map frame) to an autocar_msgs/Trajectory-shaped dict.

    ego_pose is the localization pose (x, y, yaw) in map at stamp_s.
    """
    pts = list(points)
    if len(pts) < 2:
        raise ValueError(f"autoware trajectory needs at least 2 points, got {len(pts)}")
    ts = [duration_s(p.time_from_start) for p in pts]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("autoware trajectory time_from_start must increase strictly")
    xs = [float(p.pose.position.x) for p in pts]
    ys = [float(p.pose.position.y) for p in pts]
    yaws = _unwrap([quat_yaw(p.pose.orientation) for p in pts])
    vs = [float(p.longitudinal_velocity_mps) for p in pts]
    acc = [float(p.acceleration_mps2) for p in pts]
    horizon = ts[-1]
    out = []
    for k in range(N):
        t = k * DT
        x, y = _interp(ts, xs, t), _interp(ts, ys, t)
        yaw = wrap(_interp(ts, yaws, t))
        xe, ye, yawe = map_to_ego(x, y, yaw, ego_pose)
        out.append({"t": t, "x_map": x, "y_map": y, "yaw_map": yaw, "x_ego": xe, "y_ego": ye, "yaw_ego": yawe,
                    "v": _interp(ts, vs, t), "a": _interp(ts, acc, t), "kappa": 0.0})
    for k in range(N - 1):
        ds = math.hypot(out[k + 1]["x_map"] - out[k]["x_map"], out[k + 1]["y_map"] - out[k]["y_map"])
        if ds > 1e-6:
            out[k]["kappa"] = wrap(out[k + 1]["yaw_map"] - out[k]["yaw_map"]) / ds
    out[-1]["kappa"] = out[-2]["kappa"]
    return {"stamp_s": float(stamp_s), "source": SOURCE, "degraded": horizon < MIN_HORIZON_S,
            "horizon_s": horizon, "points": out, "reasoning": "", "nav_text": ""}


def rows(traj: dict, frame: str = "map") -> list[tuple[float, float, float, float, float]]:
    """(t, x, y, yaw, v) rows, the layout closest_frenet and the shared Stanley use."""
    if frame not in ("map", "ego"):
        raise ValueError("frame must be 'map' or 'ego'")
    return [(p["t"], p[f"x_{frame}"], p[f"y_{frame}"], p[f"yaw_{frame}"], p["v"]) for p in traj["points"]]


def control_msg_to_command(control: Any, stamp_s: float, seq: int) -> dict:
    """adapter.mode:=control: autoware_control_msgs/Control to a VehicleCommand-shaped dict.

    lateral.steering_tire_angle is the steer and longitudinal.acceleration the
    accel. longitudinal.velocity is not a rack command in v0; it only goes to
    speed_ref_mps as an advisory value.
    """
    return {
        "stamp_s": float(stamp_s),
        "source": SOURCE,
        "steering_tire_angle_rad": float(control.lateral.steering_tire_angle),
        "accel_mps2": float(control.longitudinal.acceleration),
        "speed_ref_mps": float(control.longitudinal.velocity),
        "gear": GEAR_DRIVE,
        "blinker": BLINKER_OFF,
        "hold": False,
        "seq": int(seq),
    }
