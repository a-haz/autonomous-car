"""PR-09a integrated check: an Autoware-shaped trajectory through the converter
into the shared Stanley/PID on the bicycle twin, one figure-8 lap.

No Autoware runtime. Every 0.1 s (PLAN_EVERY control ticks, as G1) the test
shapes the figure-8 centerline ahead of the car as an Autoware Trajectory:
one TrajectoryPoint every AW_SPACING_M = 1.0 m over AW_HORIZON_S = 10 s at
V_CRUISE (time_from_start = arc length / V_CRUISE, centerline heading as a
quaternion, longitudinal_velocity_mps = V_CRUISE, acceleration 0), starting
at the centerline point nearest the car (tracked in a window, so the
figure-8 crossing cannot snap it). autoware_to_autocar converts it with the
localization pose, and the shared StanleyPID follows it exactly as in the
G1 loop (closest_frenet at the front axle on the map rows, 50 Hz control,
GT/INS loc stub, roadside boxes). There is no Brain A planner in the loop.

Pass rule, written before measuring, the G1 bar on the three G1 seeds:
lap completed, 0 collisions with the roadside boxes, max lateral error
under LAT_ERR_BAR_M = 0.50 m at rear and front axle, and no converted
trajectory marked degraded. Also, at every plan step the cross-track error
from the ego rows at the ego front axle equals the one from the map rows at
the map front axle within 1e-9 m (the map to ego conversion is consistent).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from autocar_autoware_adapter.convert import autoware_to_autocar, rows
from autocar_ctrl.bicycle import L_TWIN, BicycleParams
from autocar_ctrl.stanley import StanleyPID
from autocar_loc.gt_ins import GtInsStub, Localization
from autocar_plan.simple_planner import closest_frenet
from autocar_vehicle_interface.bicycle import BicycleBackend

from aw_mock import point

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "brains" / "modular" / "autocar_plan" / "test"))
import test_g1_closed_loop as g1  # noqa: E402

AW_SPACING_M = 1.0
AW_HORIZON_S = 10.0
EGO_TOL_M = 1e-9


class _Station:
    def __init__(self, lane: np.ndarray, i0: int, window_m: float = 10.0) -> None:
        self.lane, self.idx, self.m = lane, i0, len(lane)
        self.ds = float(np.mean(np.linalg.norm(np.diff(lane, axis=0), axis=1)))
        self.w = int(math.ceil(window_m / self.ds))

    def locate(self, x: float, y: float) -> int:
        cand = (self.idx + np.arange(-self.w, self.w + 1)) % self.m
        self.idx = int(cand[int(np.argmin(np.hypot(self.lane[cand, 0] - x, self.lane[cand, 1] - y)))])
        return self.idx


def autoware_trajectory(lane: np.ndarray, i: int, ds: float):
    step = max(1, int(round(AW_SPACING_M / ds)))
    n = int(math.ceil(AW_HORIZON_S * g1.V_CRUISE / (step * ds)))
    m = len(lane)
    out = []
    for j in range(n + 1):
        a, b = lane[(i + j * step) % m], lane[(i + j * step + 1) % m]
        out.append(point(j * step * ds / g1.V_CRUISE, a[0], a[1], math.atan2(b[1] - a[1], b[0] - a[0]), g1.V_CRUISE))
    return out


def run_lap(frac: float, off: float) -> dict:
    lane = g1._lane()
    i0, st0 = g1._start(lane, frac, off)
    backend = BicycleBackend(st0, BicycleParams())

    def gt():
        s = backend.state
        return (s.x, s.y, s.yaw, s.v)

    loc = Localization(GtInsStub(gt))
    station = _Station(lane, i0)
    ctrl = StanleyPID(L_TWIN)
    objects = g1._roadside_objects(lane)
    obj_polys = [g1._obj_poly(o) for o in objects]
    lat_r, lat_f = g1._LatErr(lane, i0), g1._LatErr(lane, i0)
    lap_m = station.ds * len(lane)
    rear, front = [], []
    collisions, traveled, t, n_plan, n_degraded, ego_dev = 0, 0.0, 0.0, 0, 0, 0.0
    traj = None
    for k in range(int(200.0 / g1.DT_CTRL)):
        st = backend.state
        pose = loc.step(int(round(t * 1e9)))
        fx, fy = pose.x + L_TWIN * math.cos(pose.theta), pose.y + L_TWIN * math.sin(pose.theta)
        if k % g1.PLAN_EVERY == 0:
            i = station.locate(pose.x, pose.y)
            tr = autoware_to_autocar(autoware_trajectory(lane, i, station.ds), t, (pose.x, pose.y, pose.theta))
            n_plan += 1
            n_degraded += tr["degraded"]
            traj = np.array(rows(tr, "map"))
            e_map = closest_frenet((fx, fy, pose.theta), traj)[0]
            e_ego = closest_frenet((L_TWIN, 0.0, 0.0), np.array(rows(tr, "ego")))[0]
            ego_dev = max(ego_dev, abs(e_map - e_ego))
        e, th, vref, _ = closest_frenet((fx, fy, pose.theta), traj)
        backend.set_command(ctrl.lateral(e, th, st.v), ctrl.longitudinal(st.v, vref, g1.DT_CTRL))
        prev = (st.x, st.y)
        st = backend.step(g1.DT_CTRL)
        t += g1.DT_CTRL
        traveled += math.hypot(st.x - prev[0], st.y - prev[1])
        rear.append(lat_r(st.x, st.y))
        front.append(lat_f(st.x + L_TWIN * math.cos(st.yaw), st.y + L_TWIN * math.sin(st.yaw)))
        car = g1._car_poly(st)
        collisions += sum(g1._overlap(car, op) for op in obj_polys)
        if traveled >= lap_m:
            break
    rr, ff = np.array(rear), np.array(front)
    return {"lap_done": traveled >= lap_m, "traveled": traveled, "lap_m": lap_m, "t": t, "collisions": collisions,
            "max_rear": float(rr.max()), "rms_rear": float(np.sqrt(np.mean(rr**2))),
            "max_front": float(ff.max()), "rms_front": float(np.sqrt(np.mean(ff**2))),
            "n_plan": n_plan, "n_degraded": n_degraded, "ego_dev": ego_dev}


@pytest.mark.parametrize("frac,off", g1.SEEDS)
def test_autoware_trajectory_drives_one_lap(frac, off):
    r = run_lap(frac, off)
    print(f"\nPR-09a lap start={frac:.3f} off={off:+.2f}  max_rear={r['max_rear']:.4f} rms_rear={r['rms_rear']:.4f}  "
          f"max_front={r['max_front']:.4f} rms_front={r['rms_front']:.4f}  collisions={r['collisions']}  "
          f"lap={r['traveled']:.1f}/{r['lap_m']:.1f} m t={r['t']:.1f} s  plans={r['n_plan']} "
          f"degraded={r['n_degraded']}  max |e_map - e_ego|={r['ego_dev']:.2e} m")
    assert r["lap_done"]
    assert r["collisions"] == 0
    assert r["max_rear"] < g1.LAT_ERR_BAR_M and r["max_front"] < g1.LAT_ERR_BAR_M
    assert r["n_degraded"] == 0
    assert r["ego_dev"] <= EGO_TOL_M
