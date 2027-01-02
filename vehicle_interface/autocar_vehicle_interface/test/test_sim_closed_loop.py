"""Closed-loop host chain: twin, IMU, GNSS, loc_node, Stanley core on the figure-8.

The rclpy stand-in replaces ROS transport only. SimTwinNode, SimImuNode,
SimGnssNode and LocNode run as in the other sim chain tests. The scripted
driver is not used: StanleyPID plus CenterlinePlanner close the loop on the
EKF pose (loc.last_estimate), with speed from the twin VehicleState. Lateral
error is scored on the true twin pose against the figure-8 centerline.

Duration matches the open-loop figure-8 chain tests (T_END = 30 s).

Bounds, written before measuring:
- Localization: unchanged _check_no_fault of test_sim_twin_node (RMS 0.30 m
  after the first 3 s, maximum 1.0 m, always healthy, no HOLD).
- Lateral tracking: G1 catalog bar LAT_ERR_BAR_M = 0.50 m (docs/design.md
  Verification Gates / test_g1_closed_loop / test_bicycle_backend), applied to
  the true rear-axle cross-track max. If a seed misses it, keep the bound and
  mark that case a disclosed strict xfail.
"""
from __future__ import annotations

import math

import make_figure8
import numpy as np
import pytest
from autocar_ctrl.bicycle import L_TWIN
from autocar_ctrl.frenet import closest_frenet
from autocar_ctrl.stanley import StanleyPID
from autocar_plan.simple_planner import CenterlinePlanner
from autocar_vehicle_interface.drive_profile import V_MPS
from tests.conftest import ros  # noqa: F401
from test_sim_gnss_node import (DT, GNSS_NODE, GNSS_TOPIC, HOLD_SERVICE, IMU_TOPIC, LOC_NODE, ORIGIN_PARAMS, ROOT,
                                SEEDS, SETTLE_S, T_END, WHEEL_ODOM_TOPIC)
from test_sim_imu_node import IMU_NODE, TRUTH_PARAMS
from test_sim_twin_node import COMMAND_TOPIC, STATE_TOPIC, TWIN_NODE, _check_no_fault, _command

CENTERLINE = ROOT / "maps" / "figure8_v0" / "centerline.csv"
LANELET_ID = 1
V_CRUISE = V_MPS
PLAN_EVERY = 5  # 10 Hz planner, 50 Hz control (same as G1)
LAT_ERR_BAR_M = 0.50  # G1 catalog bar from docs/design.md; do not loosen
N_STEPS = round(T_END / DT)


def _lane() -> np.ndarray:
    pts = make_figure8.load_centerline(CENTERLINE)
    xy = np.array([(p[0], p[1]) for p in pts], dtype=np.float64)
    return xy[:-1] if np.hypot(*(xy[-1] - xy[0])) < 1e-9 else xy


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    u = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab)))


class _LatErr:
    """Distance of a point to the lane, with a station window so the
    figure-8 crossing cannot snap onto the other branch."""

    def __init__(self, lane: np.ndarray, idx: int) -> None:
        self.lane, self.idx, self.m = lane, idx, len(lane)

    def __call__(self, x: float, y: float) -> float:
        cand = (self.idx + np.arange(-40, 41)) % self.m
        d = np.hypot(self.lane[cand, 0] - x, self.lane[cand, 1] - y)
        self.idx = int(cand[int(np.argmin(d))])
        p = np.array([x, y])
        return min(_seg_dist(p, self.lane[(self.idx + k) % self.m], self.lane[(self.idx + k + 1) % self.m])
                   for k in (-1, 0))


def _run(ros, seed: int) -> dict:
    lane = _lane()
    twin = ros.make(*TWIN_NODE, **TRUTH_PARAMS)
    imu = ros.make(*IMU_NODE, seed=seed)
    gnss = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, seed=seed)
    loc = ros.make(*LOC_NODE, **ORIGIN_PARAMS)
    ctrl = StanleyPID(L_TWIN)
    planner = CenterlinePlanner(lane, LANELET_ID, V_CRUISE)
    lat_rear = _LatErr(lane, 0)
    traj = None
    lights = {"lights": []}
    tracked = {"objects": []}
    rec: dict = {k: [] for k in ("t", "err", "healthy", "age", "acc", "rej", "hold", "lat")}
    end_v = 0.0
    for k in range(N_STEPS):
        t = k * DT
        ros.spin_once(twin, t)
        odom = ros.last(twin, WHEEL_ODOM_TOPIC)
        state = ros.last(twin, STATE_TOPIC)
        tx, ty = odom.pose.pose.position.x, odom.pose.pose.position.y
        tv = state.v_mps
        end_v = tv
        n_sent = len(gnss.sent[GNSS_TOPIC])
        ros.spin_once(gnss, t)
        ros.deliver(gnss, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(imu, "/sim/imu_truth", ros.last(twin, "/sim/imu_truth"))
        ros.deliver(loc, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(loc, IMU_TOPIC, ros.last(imu, IMU_TOPIC))
        for msg in gnss.sent[GNSS_TOPIC][n_sent:]:
            ros.deliver(loc, GNSS_TOPIC, msg)
        ros.spin_once(loc, t)
        est = loc.last_estimate
        assert est is not None
        rec["t"].append(t)
        rec["err"].append(math.hypot(est.x - tx, est.y - ty))
        rec["healthy"].append(loc.healthy)
        rec["age"].append(est.abs_age_s)
        rec["acc"].append(loc.ekf.n_fix_accepted)
        rec["rej"].append(loc.ekf.n_fix_rejected)
        rec["hold"].append(loc.hold_required)
        rec["lat"].append(lat_rear(tx, ty))

        if k % PLAN_EVERY == 0:
            traj = planner.step(est.xyyaw(), tracked, lights)
        assert traj is not None
        # Match stanley_pid_node: Frenet at the front axle from the EKF pose,
        # speed from the twin state (VehicleState).
        fx = est.x + L_TWIN * math.cos(est.theta)
        fy = est.y + L_TWIN * math.sin(est.theta)
        e, theta_e, v_ref, _ = closest_frenet((fx, fy, est.theta), traj)
        steer = ctrl.lateral(e, theta_e, tv)
        accel = ctrl.longitudinal(tv, v_ref, DT)
        ros.deliver(twin, COMMAND_TOPIC, _command(ros, steer, accel))

    out = {k: np.array(v) for k, v in rec.items()}
    out["n_fixes"] = len(gnss.sent[GNSS_TOPIC])
    out["hold_calls"] = len(loc.clients[HOLD_SERVICE])
    out["end_v"] = end_v
    out["state_count"] = len(twin.sent[STATE_TOPIC])
    out["lat_rms"] = float(np.sqrt(np.mean(out["lat"] ** 2)))
    out["lat_max"] = float(out["lat"].max())
    settled = out["t"] >= SETTLE_S
    out["loc_rms"] = float(np.sqrt(np.mean(out["err"][settled] ** 2)))
    out["loc_max"] = float(out["err"].max())
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_closed_loop_figure8_chain_tracks_centerline(ros, seed: int) -> None:
    r = _run(ros, seed)
    print(
        f"closed-loop figure-8 seed={seed}  loc_rms={r['loc_rms']:.4f} loc_max={r['loc_max']:.4f}  "
        f"lat_rms={r['lat_rms']:.4f} lat_max={r['lat_max']:.4f}  end_v={r['end_v']:.3f}"
    )
    assert r["state_count"] == N_STEPS
    assert r["end_v"] > 1.0
    _check_no_fault(r, f"closed-loop figure-8, seed={seed}")
    assert r["lat_max"] < LAT_ERR_BAR_M
