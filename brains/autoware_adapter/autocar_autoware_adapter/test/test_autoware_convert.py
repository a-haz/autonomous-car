"""PR-09a converter unit tests on mocked Autoware messages. No ROS, no Autoware.

Tolerances, written before measuring:
- straight constant-speed path: every resampled value within EXACT_TOL =
  1e-9 of the closed form (x = v t, y = 0, yaw = 0, v constant),
- yaw through +-pi (input samples 0.14 s apart, off the output grid): no step between consecutive output yaws (wrapped) is
  larger than the largest input step plus EXACT_TOL, and every output yaw
  is in [-pi, pi),
- horizon: under 2.0 s is degraded, 2.0 s and more is not; one point
  raises ValueError, as do times that do not increase,
- map to ego: a point 5 m ahead of the car along its heading comes out at
  x_ego = 5, y_ego = 0, yaw_ego = 0 within EXACT_TOL,
- trim and pad: always 64 points at t = k * 0.1 s; past the horizon the last
  point is held exactly,
- Duration (sec, nanosec) and float time_from_start give the same output.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from autocar_autoware_adapter.convert import (DT, MIN_HORIZON_S, N, autoware_to_autocar, control_msg_to_command,
                                              rows, wrap)
from autocar_plan import simple_planner

from aw_mock import control, point

EXACT_TOL = 1e-9
ROOT = Path(__file__).resolve().parents[4]


def _straight(v: float = 5.0, horizon: float = 10.0, step: float = 0.5, **kw):
    n = int(round(horizon / step))
    return [point(i * step, v * i * step, 0.0, 0.0, v, **kw) for i in range(n + 1)]


def test_grid_matches_the_contract():
    assert (N, DT) == (simple_planner.N, simple_planner.DT)
    idl = (ROOT / "messages" / "autocar_msgs" / "msg" / "Trajectory.idl").read_text()
    assert int(re.search(r"TRAJ_N\s*=\s*(\d+)", idl).group(1)) == N


def test_straight_constant_speed_resamples_exactly():
    tr = autoware_to_autocar(_straight(), 12.5, (0.0, 0.0, 0.0))
    assert tr["source"] == "B" and tr["stamp_s"] == 12.5 and not tr["degraded"]
    assert len(tr["points"]) == N
    for k, p in enumerate(tr["points"]):
        t = k * DT
        assert abs(p["t"] - t) <= EXACT_TOL
        assert abs(p["x_map"] - 5.0 * t) <= EXACT_TOL and abs(p["y_map"]) <= EXACT_TOL
        assert abs(p["yaw_map"]) <= EXACT_TOL and abs(p["v"] - 5.0) <= EXACT_TOL and abs(p["a"]) <= EXACT_TOL
        assert abs(p["x_ego"] - p["x_map"]) <= EXACT_TOL and abs(p["y_ego"]) <= EXACT_TOL
        assert abs(p["kappa"]) <= EXACT_TOL


def test_duration_and_float_times_agree():
    a = autoware_to_autocar(_straight(), 0.0, (1.0, 2.0, 0.3))
    b = autoware_to_autocar(_straight(as_duration=False), 0.0, (1.0, 2.0, 0.3))
    for p, q in zip(a["points"], b["points"]):
        assert all(abs(p[k] - q[k]) <= EXACT_TOL for k in p)


def _arc_through_pi(step_yaw: float = 0.07):
    # circle of radius 10 m driven at 5 m/s, heading from 2.8 rad through pi to -2.8 rad
    r, v = 10.0, 5.0
    pts = []
    y0 = 2.8
    n = int(round((2 * math.pi - 2 * 2.8) / step_yaw)) + 1
    for i in range(n + 1):
        yaw = y0 + i * step_yaw
        t = i * step_yaw * r / v
        pts.append(point(t, r * math.sin(yaw), -r * math.cos(yaw), wrap(yaw), v))
    return pts, step_yaw


def test_yaw_through_pi_has_no_jump():
    pts, step_in = _arc_through_pi()
    tr = autoware_to_autocar(pts, 0.0, (0.0, 0.0, 0.0))
    yaws = [p["yaw_map"] for p in tr["points"]]
    jumps = [abs(wrap(b - a)) for a, b in zip(yaws, yaws[1:])]
    print(f"\nyaw through pi: max output step {max(jumps):.6f} rad, input step {step_in:.6f} rad, "
          f"output range {min(yaws):.4f}..{max(yaws):.4f}")
    assert max(jumps) <= step_in + EXACT_TOL
    assert all(-math.pi <= y < math.pi for y in yaws)
    # the arc really crosses +-pi inside the 6.3 s window
    assert any(y > 3.0 for y in yaws) and any(y < -3.0 for y in yaws)
    # sensitivity (added after the first run, whose input times fell on the
    # output grid): the sketch's plain linear interpolation of the wrapped
    # input yaws does jump on this input
    ts = [p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in pts]
    raw = [math.atan2(2.0 * p.pose.orientation.w * p.pose.orientation.z,
                      1.0 - 2.0 * p.pose.orientation.z ** 2) for p in pts]
    naive = [_naive_interp(ts, raw, k * DT) for k in range(N)]
    assert max(abs(wrap(b - a)) for a, b in zip(naive, naive[1:])) > 1.0


def _naive_interp(ts, vs, tq):
    if tq <= ts[0]:
        return vs[0]
    for i in range(1, len(ts)):
        if tq <= ts[i]:
            u = (tq - ts[i - 1]) / (ts[i] - ts[i - 1])
            return vs[i - 1] + u * (vs[i] - vs[i - 1])
    return vs[-1]


def test_short_horizon_degraded_and_single_point_raises():
    assert autoware_to_autocar(_straight(horizon=1.5), 0.0, (0.0, 0.0, 0.0))["degraded"]
    assert not autoware_to_autocar(_straight(horizon=MIN_HORIZON_S), 0.0, (0.0, 0.0, 0.0))["degraded"]
    with pytest.raises(ValueError, match="at least 2 points"):
        autoware_to_autocar([point(0.0, 0.0, 0.0, 0.0, 5.0)], 0.0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="at least 2 points"):
        autoware_to_autocar([], 0.0, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="increase"):
        autoware_to_autocar([point(0.0, 0.0, 0.0, 0.0, 5.0), point(0.0, 1.0, 0.0, 0.0, 5.0)], 0.0, (0, 0, 0))


def test_trim_and_pad():
    long = autoware_to_autocar(_straight(horizon=20.0), 0.0, (0.0, 0.0, 0.0))
    assert len(long["points"]) == N and abs(long["points"][-1]["t"] - (N - 1) * DT) <= EXACT_TOL
    short = autoware_to_autocar(_straight(horizon=3.0), 0.0, (0.0, 0.0, 0.0))
    assert len(short["points"]) == N
    for p in short["points"]:
        if p["t"] >= 3.0:
            assert p["x_map"] == 15.0 and p["v"] == 5.0


def test_map_to_ego_point_ahead():
    ex, ey, eyaw = 10.0, 20.0, math.pi / 3
    ahead = (ex + 5.0 * math.cos(eyaw), ey + 5.0 * math.sin(eyaw))
    pts = [point(0.0, ahead[0], ahead[1], eyaw, 5.0),
           point(1.0, ahead[0] + 5.0 * math.cos(eyaw), ahead[1] + 5.0 * math.sin(eyaw), eyaw, 5.0),
           point(3.0, ahead[0] + 15.0 * math.cos(eyaw), ahead[1] + 15.0 * math.sin(eyaw), eyaw, 5.0)]
    p0 = autoware_to_autocar(pts, 0.0, (ex, ey, eyaw))["points"][0]
    print(f"\nmap to ego: x_ego={p0['x_ego']:.12f} y_ego={p0['y_ego']:.3e} yaw_ego={p0['yaw_ego']:.3e}")
    assert abs(p0["x_ego"] - 5.0) <= EXACT_TOL and abs(p0["y_ego"]) <= EXACT_TOL and abs(p0["yaw_ego"]) <= EXACT_TOL


def test_rows_layout():
    tr = autoware_to_autocar(_straight(), 0.0, (1.0, 0.0, 0.0))
    r_map, r_ego = rows(tr, "map"), rows(tr, "ego")
    assert len(r_map) == len(r_ego) == N and all(len(r) == 5 for r in r_map)
    assert abs(r_ego[0][1] - (r_map[0][1] - 1.0)) <= EXACT_TOL
    with pytest.raises(ValueError):
        rows(tr, "base")


def test_control_mode_maps_steer_and_accel():
    c = control_msg_to_command(control(0.12, -0.8, 4.5), 3.25, 7)
    assert c == {"stamp_s": 3.25, "source": "B", "steering_tire_angle_rad": 0.12, "accel_mps2": -0.8,
                 "speed_ref_mps": 4.5, "gear": 4, "blinker": 0, "hold": False, "seq": 7}
