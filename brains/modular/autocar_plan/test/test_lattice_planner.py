"""PR-08 G4 Frenet lattice planner unit and closed-loop tests. No ROS."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from autocar_command_gate.gate import Cmd, CommandGate, GateParams
from autocar_ctrl.bicycle import L_TWIN, BicycleParams
from autocar_ctrl.stanley import StanleyPID
from autocar_loc.gt_ins import GtInsStub, Localization
from autocar_occ.slice import from_lidar_xy
from autocar_perc.source import Perception
from autocar_perc_gt.stub import CLASS_CAR, CLASS_STATIC, LIGHT_GREEN, LIGHT_RED, GtObj, to_tracked
from autocar_plan import CenterlinePlanner, LatticePlanner, make_planner
from autocar_plan.lattice_planner import (
    COLLISION_COST,
    LAT_COST_W,
    LAT_OFFSETS_M,
    plan_lattice,
)
from autocar_plan.simple_planner import DT, HALF_W, N, STOP_MARGIN_M, StopLine, closest_frenet
from autocar_scenario_runner.score import Sample, long_jerk
from autocar_supervisor.sm import Brain, Health, Supervisor
from autocar_vehicle_interface.bicycle import BicycleBackend

import test_g1_closed_loop as g1

LINE = np.stack([np.linspace(0.0, 100.0, 401), np.zeros(401)], axis=1)
V = 5.0


def test_mode_factory_defaults_to_centerline() -> None:
    assert isinstance(make_planner("centerline", LINE, 1, V, closed=False), CenterlinePlanner)
    assert isinstance(make_planner(lane_xy=LINE, lanelet_id=1, v_cruise=V, closed=False), CenterlinePlanner)
    assert isinstance(make_planner("lattice", LINE, 1, V, closed=False), LatticePlanner)
    with pytest.raises(ValueError):
        make_planner("unknown", LINE, 1, V, closed=False)


def test_grid_has_15_candidates_and_exact_cost_ranking() -> None:
    res = plan_lattice((0.0, 0.0, 0.0), LINE, V, np.zeros((0, 2)), False)
    assert not res.degraded
    assert len(res.candidates) == 15
    lats = sorted({c.lat_m for c in res.candidates})
    vs = sorted({c.v_target for c in res.candidates})
    assert lats == sorted(LAT_OFFSETS_M)
    assert vs == [0.0, 0.5 * V, V]
    for c in res.candidates:
        assert c.traj.shape == (N, 5)
        assert np.allclose(np.diff(c.traj[:, 0]), DT)
        expected = -c.progress_m + (COLLISION_COST if c.collision else 0.0) + LAT_COST_W * abs(c.lat_m)
        assert math.isclose(c.cost, expected, abs_tol=1e-9)
    assert res.selected is not None
    assert res.selected.lat_m == 0.0 and res.selected.v_target == V
    assert res.selected.cost == min(c.cost for c in res.candidates)


def test_off_center_static_obstacle_avoids_via_clear_offset() -> None:
    # Static box at x=15, y=+0.65 blocks lat=0, +0.4, +0.8 (distance < 1.075),
    # while lat=-0.8 is 1.45 m away (> HALF_W = 1.075 m) and clear.
    obs = np.array([[15.0, 0.65]])
    res = plan_lattice((0.0, 0.0, 0.0), LINE, V, obs, False)
    assert not res.degraded
    assert res.selected is not None
    assert res.selected.lat_m < 0.0 and res.selected.v_target == V
    assert not res.selected.collision

    # Same obstacle through OccupancySlice (pre-inflated by r_inflate + track/2).
    sl = from_lidar_xy(
        np.array([[15.0, 0.65]], dtype=np.float32),
        r_inflate=0.30,
        track=1.55,
        resolution=0.10,
        width=250,
        height=80,
        origin_x=0.0,
        origin_y=-4.0,
    )
    res_occ = plan_lattice((0.0, 0.0, 0.0), LINE, V, np.zeros((0, 2)), False, occ=sl)
    assert not res_occ.degraded and res_occ.selected is not None
    assert res_occ.selected.lat_m < 0.0 and res_occ.selected.v_target == V

    # Same obstacle through static PredictedObjects.
    pred = {"objects": [{"id": 7, "points": [{"x": 15.0, "y": 0.65, "v": 0.0} for _ in range(10)]}]}
    res_pred = plan_lattice((0.0, 0.0, 0.0), LINE, V, np.zeros((0, 2)), False, predicted=pred)
    assert not res_pred.degraded and res_pred.selected is not None
    assert res_pred.selected.lat_m < 0.0 and res_pred.selected.v_target == V


def test_all_blocked_outputs_stop_and_degraded() -> None:
    wall = np.stack([np.full(9, 10.0), np.linspace(-2.0, 2.0, 9)], axis=1)
    pl = LatticePlanner(LINE, 1, V, closed=False)
    tracked = to_tracked(
        0,
        [GtObj(10 + i, CLASS_STATIC, float(x), float(y), 0.0, 0.5, 0.5, 1.0) for i, (x, y) in enumerate(wall)],
    )
    traj = pl.step((0.0, 0.0, 0.0), tracked, {"lights": []})
    assert pl.degraded is True
    assert pl.last_result is not None and pl.last_result.selected is None
    assert np.all(traj[:, 4] == 0.0)
    assert np.allclose(np.diff(traj[:, 1]), V * DT)  # geometry preserved for heading


def test_moving_actors_ignored_and_stop_lines_bound_by_lanelet() -> None:
    # Moving actor right on centerline (cut_in): must NOT block or zero v.
    moving_tracked = to_tracked(0, [GtObj(1, CLASS_CAR, 12.0, 0.0, 0.0, 4.5, 1.8, 1.5, vx=3.0)])
    moving_pred = {"objects": [{"id": 1, "points": [{"x": 12.0 + 0.3 * k, "y": 0.0, "v": 3.0} for k in range(10)]}]}
    sl = [StopLine(11, 12.0, 12.0, 0.0)]
    pl = LatticePlanner(LINE, 11, V, closed=False, stop_lines=sl)
    other_red = {"lights": [{"lanelet_id": 12, "light_state": LIGHT_RED}]}
    green = {"lights": [{"lanelet_id": 11, "light_state": LIGHT_GREEN}]}
    own_red = {"lights": [{"lanelet_id": 11, "light_state": LIGHT_RED}]}

    for lights in (other_red, green):
        traj = pl.step((0.0, 0.0, 0.0), moving_tracked, lights, predicted=moving_pred)
        assert not pl.degraded
        assert pl.last_result is not None and pl.last_result.selected is not None
        assert pl.last_result.selected.lat_m == 0.0
        assert np.all(traj[:, 4] == V)

    red_traj = pl.step((0.0, 0.0, 0.0), to_tracked(0, []), own_red)
    assert not pl.degraded
    s_q = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(red_traj[:, 1:3], axis=0), axis=1))))
    assert red_traj[0, 4] > 0.0
    assert np.all(red_traj[s_q >= 12.0 - STOP_MARGIN_M, 4] == 0.0)


def _poly_gap(a: np.ndarray, b: np.ndarray) -> float:
    if g1._overlap(a, b):
        return 0.0
    best = math.inf
    for p, q in ((a, b), (b, a)):
        for v in p:
            for i in range(4):
                s0, s1 = q[i], q[(i + 1) % 4]
                d = s1 - s0
                u = min(1.0, max(0.0, float(np.dot(v - s0, d) / max(float(np.dot(d, d)), 1e-12))))
                best = min(best, float(np.hypot(*(v - s0 - u * d))))
    return best


def _run_off_center_obstacle(mode: str, t_end_s: float = 22.0) -> dict:
    lane = g1._lane()
    i0, st0 = g1._start(lane, 0.0, 0.0)
    ds = float(np.mean(np.linalg.norm(np.diff(lane, axis=0), axis=1)))
    obs_idx = int(round(40.0 / ds)) % len(lane)
    a, b = lane[obs_idx], lane[(obs_idx + 1) % len(lane)]
    obs_yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    # Off-center 0.6 x 0.6 m static box at +0.65 m left of centerline (inside HALF_W=1.075 m).
    obs_off = 0.65
    ox = float(a[0] - obs_off * math.sin(obs_yaw))
    oy = float(a[1] + obs_off * math.cos(obs_yaw))
    obs = GtObj(500, CLASS_STATIC, ox, oy, obs_yaw, 0.6, 0.6, 1.0)
    obs_poly = g1._obj_poly(obs)
    road = g1._roadside_objects(lane)
    all_objs = road + [obs]
    all_polys = [g1._obj_poly(o) for o in all_objs]

    backend = BicycleBackend(st0, BicycleParams())
    loc = Localization(GtInsStub(lambda: (backend.state.x, backend.state.y, backend.state.yaw, backend.state.v)))
    perc = Perception("gt", lambda: all_objs)
    planner = make_planner(mode, lane, g1.LANELET_ID, g1.V_CRUISE)
    ctrl = StanleyPID(L_TWIN)
    sup = Supervisor()
    assert sup.request_arm(Brain.A)
    gate = CommandGate(GateParams(dt=g1.DT_CTRL))
    no_occ = np.zeros((0, 2), np.float32)
    health = Health(True, True, True, True, True, True, False, False, False, 0.0)

    samples: list[Sample] = []
    traj = None
    traveled = 0.0
    min_clear = math.inf
    collisions = 0
    max_lat = 0.0
    post_pass_lats: list[float] = []
    any_degraded = False
    for k in range(int(round(t_end_s / g1.DT_CTRL))):
        t = k * g1.DT_CTRL
        stamp = int(round(t * 1e9))
        st = backend.state
        pose = loc.step(stamp)
        state = sup.step(health)
        if k % g1.PLAN_EVERY == 0:
            perc.step(stamp)
            traj = planner.step(pose.xyyaw(), perc.msg(), {"lights": []})
            if getattr(planner, "degraded", False):
                any_degraded = True
        pfx, pfy = pose.x + L_TWIN * math.cos(pose.theta), pose.y + L_TWIN * math.sin(pose.theta)
        e, th, vref, _ = closest_frenet((pfx, pfy, pose.theta), traj)
        raw = Cmd(t, ctrl.lateral(e, th, st.v), ctrl.longitudinal(st.v, vref, g1.DT_CTRL), False, k, "A")
        out = gate.tick(t, raw, state.name, None, no_occ, pose.xyyaw(), st.v, False)
        car = g1._car_poly(SimpleNamespace(x=st.x, y=st.y, yaw=st.yaw))
        c_hits = sum(g1._overlap(car, p) for p in all_polys)
        collisions += c_hits
        min_clear = min(min_clear, _poly_gap(car, obs_poly))
        lat_err = float(np.min(np.hypot(lane[:, 0] - st.x, lane[:, 1] - st.y)))
        max_lat = max(max_lat, lat_err)
        if traveled >= 75.0:
            post_pass_lats.append(lat_err)
        samples.append(Sample(t, st.x, st.y, st.yaw, st.v, c_hits, out.verdict, state.name, True))
        backend.set_command(out.cmd.steer, out.cmd.accel)
        prev = (st.x, st.y)
        st = backend.step(g1.DT_CTRL)
        traveled += math.hypot(st.x - prev[0], st.y - prev[1])

    jerks = long_jerk(samples)
    peak_jerk = max((abs(j) for j in jerks), default=0.0)
    return {
        "traveled": traveled,
        "final_v": backend.state.v,
        "collisions": collisions,
        "min_clear": min_clear,
        "max_lat": max_lat,
        "post_pass_lat": max(post_pass_lats) if post_pass_lats else math.inf,
        "peak_jerk": peak_jerk,
        "degraded": any_degraded,
    }


def test_closed_loop_lattice_passes_off_center_obstacle_where_centerline_stops() -> None:
    cl = _run_off_center_obstacle("centerline")
    lat = _run_off_center_obstacle("lattice")
    print(
        f"\nPR-08 lattice figure8_v0 off-center obstacle: "
        f"lattice traveled={lat['traveled']:.2f} m min_clear={lat['min_clear']:.4f} m "
        f"max_lat={lat['max_lat']:.4f} m post_pass_lat={lat['post_pass_lat']:.4f} m "
        f"peak_jerk={lat['peak_jerk']:.4f} collisions={lat['collisions']} degraded={lat['degraded']} | "
        f"centerline traveled={cl['traveled']:.2f} m final_v={cl['final_v']:.4f} m/s collisions={cl['collisions']}"
    )
    # CenterlinePlanner stops before the s=40 m obstacle.
    assert cl["collisions"] == 0
    assert cl["final_v"] < 0.05 and cl["traveled"] < 40.0
    # LatticePlanner smoothly passes it and returns to centerline.
    assert lat["collisions"] == 0
    assert lat["min_clear"] > 0.0
    assert lat["traveled"] > 90.0
    assert lat["post_pass_lat"] < 0.25
    assert lat["peak_jerk"] <= GateParams().jerk_max + 1e-6
    assert not lat["degraded"]
