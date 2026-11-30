"""G2 gate on the Python NDT stand-in, end to end.

docs/design.md, Verification Gates, G2: real loc (NDT), no GT pose, GT
perception still allowed. Pass: the G1 bar (3 seeds, 0 collision, lat err
< 0.50 m) plus loc alive and a 2 s GNSS dropout that goes DEGRADED and does
not flip.

Loop: Brain A centerline planner and the shared StanleyPID, through the
command gate with the supervisor stepped at 50 Hz and the loc HOLD
escalation wired, closed on the bicycle twin over one lap of the figure-8.
The pose the planner, controller and gate see is EkfLoc's, with NDT on
against the built cell map maps/figure8_v0/ndt_cells.csv and the default
fixed R (ndt_r="fixed"). Ground truth only feeds the simulated sensors
(IMU, wheel odometry, GNSS, lidar raycast), GT perception of the roadside
boxes, and the scoring below.

Pass rule, written before measuring, per seed (G1 seeds and roadside
boxes):
- 0 collisions with the roadside boxes,
- max lateral error under LAT_ERR_BAR_M = 0.50 m at both the rear and the
  front axle (GT, to the centerline), over the lap,
- loc alive: no HOLD, hold_required never set, a pose every tick, and loc
  unhealthy only inside the loc_drop window [T_DROP, T_DROP + DROP_S +
  UNHEALTHY_TAIL_S),
- a DROP_S = 2 s loc_drop at T_DROP (mutes GNSS and NDT) gives DEGRADED,
  exactly one DEGRADED episode in the lap (enter once, leave once, never
  flip back and forth), and RUNNING again by the end,
- the lap is completed.
Run "gnss_off" repeats this with GNSS muted for the whole lap after the
first second (inject_gnss_outage), so NDT is the only absolute fix.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from autocar_command_gate.gate import Cmd, CommandGate, GateParams
from autocar_ctrl.bicycle import L_TWIN, BicycleParams
from autocar_ctrl.stanley import StanleyPID
from autocar_loc.ekf import EkfLoc
from autocar_loc.gt_ins import Localization
from autocar_loc.ndt2d import Ndt2D
from autocar_perc.source import Perception
from autocar_plan.simple_planner import CenterlinePlanner, closest_frenet
from autocar_supervisor.sm import Brain, St, Supervisor
from autocar_vehicle_interface.bicycle import BicycleBackend
from autocar_vehicle_interface.lidar2d import LandmarkMap, SimLidar2D
from test_g1_closed_loop import (DT_CTRL, LANELET_ID, LAT_ERR_BAR_M, PLAN_EVERY, ROOT, SEEDS, V_CRUISE, _car_poly,
                                 _lane, _LatErr, _obj_poly, _overlap, _roadside_objects, _start)
from test_g2_loc_drop import _health

MAP_DIR = ROOT / "maps" / "figure8_v0"
PARAMS = [(n, f, o) for n, (f, o) in enumerate(SEEDS)]
T_DROP = 30.0
DROP_S = 2.0
UNHEALTHY_TAIL_S = 1.0
T_GNSS_OFF = 1.0
T_MAX = 200.0
NDT_R = "fixed"

_LMAP = LandmarkMap.from_csv(MAP_DIR / "landmarks.csv")
_NDT = Ndt2D.from_cell_map(MAP_DIR / "ndt_cells.csv")


def run_gate(seed: int, frac: float, off: float, gnss_off: bool) -> dict:
    lane = _lane()
    i0, st0 = _start(lane, frac, off)
    backend = BicycleBackend(st0, BicycleParams())
    backend.attach_lidar(SimLidar2D(_LMAP, seed=1000 + seed))

    def gt():  # simulated sensors only
        s = backend.state
        return (s.x, s.y, s.yaw, s.v)

    ekf = EkfLoc(gt, seed=seed, ndt=_NDT, scan=lambda: backend.lidar.points(backend.lidar_scan()), ndt_r=NDT_R)
    loc = Localization(ekf)
    objects = _roadside_objects(lane)
    obj_polys = [_obj_poly(o) for o in objects]
    perc = Perception("gt", lambda: objects)
    ctrl = StanleyPID(L_TWIN)
    planner = CenterlinePlanner(lane, LANELET_ID, V_CRUISE)
    lat_r, lat_f = _LatErr(lane, i0), _LatErr(lane, i0)
    lap_m = float(np.mean(np.linalg.norm(np.diff(lane, axis=0), axis=1))) * len(lane)
    sup = Supervisor()
    assert sup.request_arm(Brain.A)
    gate = CommandGate(GateParams(dt=DT_CTRL))
    no_occ = np.zeros((0, 2), np.float32)
    lights = {"lights": []}
    traj = None
    rec = {k: [] for k in ("t", "state", "healthy", "hold_req", "rear", "front")}
    collisions, traveled, dropped, gnss_muted, n_pose = 0, 0.0, False, False, 0
    for k in range(int(round(T_MAX / DT_CTRL))):
        t = k * DT_CTRL
        stamp = int(round(t * 1e9))
        if gnss_off and not gnss_muted and t >= T_GNSS_OFF - 1e-9:
            assert ekf.inject_gnss_outage(T_MAX, stamp)["ok"]
            gnss_muted = True
        if not dropped and t >= T_DROP - 1e-9:
            assert ekf.inject_loc_drop(DROP_S, stamp)["ok"]
            dropped = True
        st = backend.state
        pose = loc.step(stamp)
        n_pose += pose is not None
        if loc.hold_required and sup.state in (St.RUNNING, St.DEGRADED):
            assert sup.request_hold()
        state = sup.step(_health(loc.healthy))
        if k % PLAN_EVERY == 0:
            perc.step(stamp)
            traj = planner.step(pose.xyyaw(), perc.msg(), lights)
        fx, fy = pose.x + L_TWIN * math.cos(pose.theta), pose.y + L_TWIN * math.sin(pose.theta)
        e, th, vref, _ = closest_frenet((fx, fy, pose.theta), traj)
        raw = Cmd(t, ctrl.lateral(e, th, st.v), ctrl.longitudinal(st.v, vref, DT_CTRL), False, k, "A")
        out = gate.tick(t, raw, state.name, None, no_occ, pose.xyyaw(), st.v, False)
        backend.set_command(out.cmd.steer, out.cmd.accel)
        prev = (st.x, st.y)
        st = backend.step(DT_CTRL)
        traveled += math.hypot(st.x - prev[0], st.y - prev[1])
        car = _car_poly(st)
        collisions += sum(_overlap(car, op) for op in obj_polys)
        for key, val in (("t", t), ("state", state), ("healthy", loc.healthy), ("hold_req", loc.hold_required),
                         ("rear", lat_r(st.x, st.y)),
                         ("front", lat_f(st.x + L_TWIN * math.cos(st.yaw), st.y + L_TWIN * math.sin(st.yaw)))):
            rec[key].append(val)
        if traveled >= lap_m:
            break
    t = np.array(rec["t"])
    states = rec["state"]
    deg = np.array([s is St.DEGRADED for s in states])
    enters = int(np.sum(deg[1:] & ~deg[:-1]))
    leaves = int(np.sum(~deg[1:] & deg[:-1]))
    rear, front = np.array(rec["rear"]), np.array(rec["front"])
    healthy = np.array(rec["healthy"])
    win = (t >= T_DROP - 1e-9) & (t < T_DROP + DROP_S + UNHEALTHY_TAIL_S - 1e-9)
    return {
        "seed": seed, "run": "gnss_off" if gnss_off else "nominal", "lap_done": traveled >= lap_m,
        "t_end": float(t[-1]), "collisions": collisions,
        "max_rear": float(rear.max()), "rms_rear": float(np.sqrt(np.mean(rear**2))),
        "max_front": float(front.max()), "rms_front": float(np.sqrt(np.mean(front**2))),
        "states": states, "t": t, "final": states[-1].name, "deg_s": float(deg.sum() * DT_CTRL),
        "deg_enters": enters, "deg_leaves": leaves, "hold": St.HOLD in states,
        "hold_req": bool(np.any(rec["hold_req"])), "unhealthy_outside": int(np.sum(~healthy[~win & (t >= 1.0)])),
        "n_pose": n_pose, "n_ticks": len(t),
        "ndt_acc": ekf.n_ndt_accepted, "ndt_rej": ekf.n_ndt_rejected, "ndt_nc": ekf.n_ndt_not_converged,
        "ndt_slow": ekf.n_ndt_slow, "gnss_acc": ekf.n_fix_accepted,
    }


def row(r: dict) -> str:
    return (f"{r['run']:<8} seed={r['seed']} lap={r['lap_done']} t={r['t_end']:.1f} s  "
            f"lat rear max={r['max_rear']:.4f} rms={r['rms_rear']:.4f}  front max={r['max_front']:.4f} "
            f"rms={r['rms_front']:.4f} m  collisions={r['collisions']}  final={r['final']}  "
            f"DEGRADED {r['deg_s']:.2f} s ({r['deg_enters']} in/{r['deg_leaves']} out)  hold={r['hold']}  "
            f"unhealthy outside drop={r['unhealthy_outside']}  ndt acc={r['ndt_acc']} rej={r['ndt_rej']} "
            f"nc={r['ndt_nc']} slow={r['ndt_slow']}  gnss acc={r['gnss_acc']}")


def check(r: dict) -> None:
    assert r["lap_done"]
    assert r["collisions"] == 0
    assert r["max_rear"] < LAT_ERR_BAR_M and r["max_front"] < LAT_ERR_BAR_M
    assert not r["hold"] and not r["hold_req"]
    assert r["n_pose"] == r["n_ticks"]
    assert r["unhealthy_outside"] == 0
    assert r["deg_enters"] == 1 and r["deg_leaves"] == 1
    t_deg = float(r["t"][[s is St.DEGRADED for s in r["states"]].index(True)])
    assert T_DROP <= t_deg < T_DROP + DROP_S + UNHEALTHY_TAIL_S
    assert {s for s, ti in zip(r["states"], r["t"]) if ti >= 1.0} <= {St.RUNNING, St.DEGRADED}
    assert r["final"] == "RUNNING"


@pytest.mark.parametrize("seed,frac,off", PARAMS)
def test_g2_gate_nominal(seed, frac, off):
    r = run_gate(seed, frac, off, gnss_off=False)
    print("\nG2 gate " + row(r))
    check(r)


@pytest.mark.parametrize("seed,frac,off", PARAMS)
def test_g2_gate_ndt_only(seed, frac, off):
    r = run_gate(seed, frac, off, gnss_off=True)
    print("\nG2 gate " + row(r))
    check(r)
