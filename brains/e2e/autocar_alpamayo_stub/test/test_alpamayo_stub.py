"""PR-10 Brain C contract stub tests. No GPU, no ROS.

Tolerances, written before measuring:
- yaw_to_R then R_to_yaw returns the yaw within ROUND_TRIP_TOL = 1e-12 rad
  (compared after wrapping), including at and around +-pi.
- The stub grid is 64 points with t_k = 0.1 k within GRID_TOL = 1e-12 s.
- Finite-diff v equals min(v, 4.0) within EXACT_TOL = 1e-9 m/s, finite-diff a
  is 0 within EXACT_TOL, on a straight stub.
- On a constant-radius arc sampled at 0.1 s, finite-diff kappa uses the chord,
  so kappa = dtheta / (2 R sin(dtheta / 2)), off from 1/R by about
  dtheta^2 / 24 relative. KAPPA_REL_TOL = 1e-3 relative to 1/R, for
  dtheta up to 0.1 rad (bound about 4.2e-4).
"""
from __future__ import annotations

import math

import pytest
from autocar_alpamayo_stub.stub import (
    CAM_CH,
    CAM_H,
    CAM_W,
    CAMERAS,
    DT,
    N,
    AlpamayoAdapter,
    R_to_yaw,
    finite_diff,
    rows,
    stub_trajectory,
    wrap,
    yaw_to_R,
)

ROUND_TRIP_TOL = 1e-12
GRID_TOL = 1e-12
EXACT_TOL = 1e-9
KAPPA_REL_TOL = 1e-3

ALL_CAMS = {k: b"\x07" * 12 for k in CAMERAS}


def _hist(n: int = 16, yaw: float = 0.3):
    return [(0.1 * i, 0.05 * i, yaw) for i in range(n)]


def test_yaw_round_trip_across_pi():
    eps = [0.0, 1e-12, 1e-9, 1e-6, 1e-3]
    yaws = [math.pi - e for e in eps] + [-math.pi + e for e in eps] + [math.pi, -math.pi]
    yaws += [-math.pi + 2 * math.pi * k / 360 for k in range(361)]
    worst = 0.0
    for y in yaws:
        R = yaw_to_R(y)
        out = R_to_yaw(R)
        assert -math.pi <= out <= math.pi
        worst = max(worst, abs(wrap(out - y)))
        det = R[0][0] * R[1][1] - R[0][1] * R[1][0]
        assert abs(det - 1.0) < ROUND_TRIP_TOL
    print(f"\nC round trip: {len(yaws)} yaws, max |wrap(R_to_yaw(yaw_to_R(y)) - y)| = {worst:.3e} rad")
    assert worst <= ROUND_TRIP_TOL


@pytest.mark.parametrize("v_cmd", [0.0, 0.5, 2.0, 4.0, 5.0, 10.0])
def test_stub_grid_and_finite_diff_speed(v_cmd):
    out = AlpamayoAdapter("stub").infer(ALL_CAMS, _hist(), v_cmd, 12.5)
    pts = out["points"]
    assert len(pts) == N == 64 and out["source"] == "C" and out["frame_id"] == "base_link"
    assert all(abs(p["t"] - k * DT) <= GRID_TOL for k, p in enumerate(pts))
    assert abs(pts[-1]["t"] - 6.3) <= GRID_TOL
    want = min(v_cmd, 4.0)
    v_err = max(abs(p["v"] - want) for p in pts)
    a_err = max(abs(p["a"]) for p in pts)
    print(f"\nC stub v_cmd={v_cmd:.1f} want={want:.1f} max |v_fd - want|={v_err:.3e} max |a_fd|={a_err:.3e}")
    assert v_err <= EXACT_TOL and a_err <= EXACT_TOL
    assert not out["degraded"]


def test_finite_diff_ignores_backend_v_a_kappa():
    raw = stub_trajectory(3.0, 0.0, 0.0)["points"]
    for p in raw:
        p["v"], p["a"], p["kappa"] = 999.0, -999.0, 999.0
    pts = finite_diff(raw)
    assert all(abs(p["v"] - 3.0) <= EXACT_TOL and abs(p["a"]) <= EXACT_TOL and p["kappa"] == 0.0 for p in pts)


@pytest.mark.parametrize("n", [0, 15, 17])
def test_history_must_be_exactly_16(n):
    with pytest.raises(ValueError, match="exactly 16 ego-history waypoints"):
        AlpamayoAdapter("stub").infer(ALL_CAMS, _hist(n), 2.0, 0.0)


@pytest.mark.parametrize("backend", ["student", "offboard10b"])
def test_real_backends_not_implemented(backend):
    with pytest.raises(NotImplementedError):
        AlpamayoAdapter(backend).infer(ALL_CAMS, _hist(), 2.0, 0.0)
    with pytest.raises(ValueError):
        AlpamayoAdapter("alpamayo15")


@pytest.mark.parametrize("images,missing", [
    ({}, list(CAMERAS)),
    (None, list(CAMERAS)),
    ({"wide": b"\x01" * 30}, ["long", "sl", "sr"]),
    ({"wide": b"\x01" * 30, "long": None, "sl": b"\x02" * 30, "sr": b"\x03" * 30}, ["long"]),
])
def test_missing_cameras_degrade_not_crash(images, missing):
    out = AlpamayoAdapter("stub").infer(images, _hist(), 2.0, 0.0)
    assert out["degraded"] is True and out["missing_cameras"] == missing
    assert len(out["points"]) == N
    frames, miss = AlpamayoAdapter.frames(images)
    assert miss == missing and set(frames) == set(CAMERAS)
    size = 30 if images else CAM_W * CAM_H * CAM_CH
    for k in missing:
        assert len(frames[k]) == size and not any(frames[k])
    for k in set(CAMERAS) - set(missing):
        assert frames[k] == images[k]


def _arc(radius: float, v: float, yaw0: float, turn: int):
    """Constant-radius arc in ego, 64 points at 0.1 s, as (x, y, z, R_rot) waypoints."""
    w = turn * v / radius
    cx, cy = -turn * radius * math.sin(yaw0), turn * radius * math.cos(yaw0)
    pts = []
    for k in range(N):
        th = yaw0 + w * k * DT
        pts.append({"t": k * DT, "x_ego": cx + turn * radius * math.sin(th), "y_ego": cy - turn * radius * math.cos(th),
                    "z_ego": 0.0, "R_rot": yaw_to_R(th)})
    return pts


@pytest.mark.parametrize("radius,v,yaw0,turn", [
    (10.0, 4.0, 0.0, 1), (10.0, 4.0, 0.0, -1), (5.0, 4.0, 0.0, 1), (20.0, 2.0, 0.0, -1),
    (10.0, 4.0, math.pi - 1.0, 1),  # heading runs through +pi
    (10.0, 4.0, -math.pi + 1.0, -1),  # heading runs through -pi
])
def test_finite_diff_kappa_on_arc(radius, v, yaw0, turn):
    pts = finite_diff(_arc(radius, v, yaw0, turn))
    want = turn / radius
    rel = max(abs(p["kappa"] - want) / abs(want) for p in pts)
    dth = v * DT / radius
    v_rel = max(abs(p["v"] - v) / v for p in pts)
    print(f"\nC arc R={radius:.0f} v={v:.0f} yaw0={yaw0:+.3f} turn={turn:+d} dtheta={dth:.3f}: "
          f"max rel kappa err={rel:.3e} (dtheta^2/24={dth * dth / 24:.3e}), max rel v err={v_rel:.3e}")
    assert rel <= KAPPA_REL_TOL


def test_rows_ego_and_map():
    out = AlpamayoAdapter("stub").infer(ALL_CAMS, _hist(), 2.0, 0.0)
    ego = rows(out)
    mp = rows(out, (10.0, 20.0, math.pi / 2))
    assert len(ego) == len(mp) == N
    t, x, y, yaw, v = mp[10]
    assert abs(x - 10.0) <= EXACT_TOL and abs(y - (20.0 + ego[10][1])) <= EXACT_TOL
    assert abs(wrap(yaw - math.pi / 2)) <= EXACT_TOL and abs(v - 2.0) <= EXACT_TOL
