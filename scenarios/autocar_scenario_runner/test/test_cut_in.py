"""PR-08 cut_in scenario: one actor merges into the car's lane ahead.

Loop (built here, as for red_light): GT/INS stub, Perception("gt") with the
G1 roadside boxes plus the actor, CenterlinePlanner(lanelet 1), StanleyPID,
Supervisor (armed A, all health true), CommandGate(dt = 0.02) fed the RSS
lead from select_lead on the GT objects (centers, speeds, as gate_node does),
bicycle twin, 50 Hz control, 10 Hz plan. The actor appears T_INJECT_S after
the start (the car is at cruise by then), lead_dx ahead along the lane,
lane_offset to the left, at the car's speed plus v_rel, and merges as set in
cut_in.py (holds 1.0 s, then 3.0 s half-cosine into the lane). The run ends
T_RUN_S after the actor appears. lead_dx, v_rel, lane_offset and the seeds
come from scenarios/catalog.yaml. Samples are the true state each tick;
contacts count overlaps of the car's base_link rectangle with the actor's
and the roadside boxes' footprints.

Pass rule, written before measuring:
- Brain A, each catalog seed: 0 collisions; gate holds (RSS or any other)
  are allowed and the jerk they cause is not a failure; planner_slams == 0,
  where a slam is a plan made while the actor exists whose speed reaches 0
  sooner than v_ego / GateParams().a_hold (3.0 m/s^2), i.e. a minimum time
  to v = 0; max lateral error within the G1 0.50 m bar.
- Control: the same run with the planner and the gate both ignoring the
  actor (it is left out of what they see) fails, with collisions >= 1.
Measured: on Dec 14 Brain A collided on all three seeds (gate RSS on the
center distance). With the bumper to bumper gap (Dec 15) seeds 0 and 2
passed and seed 1 touched the merging car. With the lead picked up by its
footprint in a corridor that follows the planned path (Dec 17) all three
pass; the pass rule was not changed.
Reported, not barred: min gap between footprints, gate holds and RSS holds,
time from the actor appearing to the car stopping (v < 0.05), peak jerk.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from autocar_command_gate.gate import Cmd, CommandGate, GateParams, select_lead
from autocar_ctrl.bicycle import L_TWIN, BicycleParams
from autocar_ctrl.stanley import StanleyPID
from autocar_loc.gt_ins import GtInsStub, Localization
from autocar_perc.source import Perception
from autocar_perc_gt import stub as perc_gt
from autocar_plan import make_planner
from autocar_plan.simple_planner import closest_frenet
from autocar_scenario_runner import cut_in as ci
from autocar_scenario_runner import red_light as rl
from autocar_scenario_runner.score import Sample
from autocar_supervisor.sm import Brain, Health, Supervisor
from autocar_vehicle_interface.bicycle import BicycleBackend

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "brains" / "modular" / "autocar_plan" / "test"))
import test_g1_closed_loop as g1  # noqa: E402

CATALOG = ROOT / "scenarios" / "catalog.yaml"
T_INJECT_S = 10.0
T_RUN_S = 25.0
ACTOR_ID = 900


def _health() -> Health:
    return Health(odd=True, loc=True, perc=True, brain=True, mcu=True, gate=True,
                  e_stop=False, collision=False, second_miss=False, cmd_age_s=0.0)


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


def run_cut_in(seed: int, *, ignore_actor: bool = False, planner_mode: str = "centerline") -> dict:
    spec = ci.spec_from_catalog(CATALOG)
    lane = g1._lane()
    m = len(lane)
    ds = float(np.mean(np.linalg.norm(np.diff(lane, axis=0), axis=1)))
    lap = ds * m
    frac, off = g1.SEEDS[seed]
    i0, st0 = g1._start(lane, frac, off)
    backend = BicycleBackend(st0, BicycleParams())

    def gt():
        s = backend.state
        return (s.x, s.y, s.yaw, s.v)

    loc = Localization(GtInsStub(gt))
    road = g1._roadside_objects(lane)
    road_polys = [g1._obj_poly(o) for o in road]
    actor: perc_gt.GtObj | None = None
    act = {}

    def lane_at(s_m: float, lat: float) -> tuple[float, float, float]:
        k = (s_m % lap) / ds
        i = int(math.floor(k)) % m
        u = k - math.floor(k)
        a, b = lane[i], lane[(i + 1) % m]
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        x, y = a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
        return x - lat * math.sin(yaw), y + lat * math.cos(yaw), yaw

    perc_seen = Perception("gt", lambda: road + ([actor] if actor is not None and not ignore_actor else []))
    planner = make_planner(planner_mode, lane, g1.LANELET_ID, g1.V_CRUISE)
    ctrl = StanleyPID(L_TWIN)
    sup = Supervisor()
    assert sup.request_arm(Brain.A)
    gp = GateParams(dt=g1.DT_CTRL)
    gate = CommandGate(gp)
    no_occ = np.zeros((0, 2), np.float32)
    path = [tuple(p) for p in lane]
    rear = rl.PathStation(path, closed=True, start_idx=i0)
    samples, traj = [], None
    slams = 0
    min_gap, t_min_gap = math.inf, None
    rss_holds = 0
    t_stop = None
    t_pickup = None
    n_ticks = int(round((T_INJECT_S + T_RUN_S) / g1.DT_CTRL))
    for k in range(n_ticks):
        t = k * g1.DT_CTRL
        stamp = int(round(t * 1e9))
        st = backend.state
        s_car = rear(st.x, st.y)
        if actor is None and t >= T_INJECT_S - 1e-9:
            act = {"t0": t, "s0": s_car + spec.lead_dx, "v": st.v + spec.v_rel}
        if act:
            tau = t - act["t0"]
            lat = ci.lateral_offset(tau, spec.lane_offset)
            ax, ay, ayaw = lane_at(act["s0"] + act["v"] * tau, lat)
            dlat = (ci.lateral_offset(tau + 0.01, spec.lane_offset) - lat) / 0.01
            hdg = ayaw + math.atan2(dlat, act["v"])
            actor = perc_gt.GtObj(ACTOR_ID, ci.CLASS_CAR, ax, ay, hdg, ci.ACTOR_L, ci.ACTOR_W, ci.ACTOR_H,
                                  act["v"] * math.cos(hdg), act["v"] * math.sin(hdg))
        pose = loc.step(stamp)
        state = sup.step(_health())
        if k % g1.PLAN_EVERY == 0:
            perc_seen.step(stamp)
            traj = planner.step(pose.xyyaw(), perc_seen.msg(), {"lights": []})
            if actor is not None and ci.plan_slams(list(traj[:, 4]), list(traj[:, 0]), st.v, gp.a_hold):
                slams += 1
        lead = None
        if actor is not None and not ignore_actor:
            lead = select_lead([(ci.CLASS_CAR, actor.x, actor.y)], pose.xyyaw(), st.v, gp, [act["v"]], [actor.l],
                               [actor.w], [actor.yaw], traj[:, 1:3])
            if lead is not None and t_pickup is None:
                t_pickup = t - act["t0"]
        pfx, pfy = pose.x + L_TWIN * math.cos(pose.theta), pose.y + L_TWIN * math.sin(pose.theta)
        e, th, vref, _ = closest_frenet((pfx, pfy, pose.theta), traj)
        raw = Cmd(t, ctrl.lateral(e, th, st.v), ctrl.longitudinal(st.v, vref, g1.DT_CTRL), False, k, "A")
        out = gate.tick(t, raw, state.name, lead, no_occ, pose.xyyaw(), st.v, False)
        if out.reason == "rss":
            rss_holds += 1
        car = g1._car_poly(SimpleNamespace(x=st.x, y=st.y, yaw=st.yaw))
        contacts = sum(g1._overlap(car, p) for p in road_polys)
        if actor is not None:
            gap = _poly_gap(car, g1._obj_poly(actor))
            contacts += gap == 0.0
            if gap < min_gap:
                min_gap, t_min_gap = gap, t
            if t_stop is None and st.v < 0.05:
                t_stop = t - act["t0"]
        samples.append(Sample(t, st.x, st.y, st.yaw, st.v, contacts, out.verdict, state.name, True))
        backend.set_command(out.cmd.steer, out.cmd.accel)
        backend.step(g1.DT_CTRL)
    notes = [f"min_gap_m={min_gap:.4f}", f"rss_holds={rss_holds}",
             "time_to_stop_s=" + ("none" if t_stop is None else f"{t_stop:.2f}")]
    sc = ci.score_cut_in(samples, path, brain="A", seed=seed, wheelbase_m=L_TWIN, start_idx=i0,
                         max_lat=g1.LAT_ERR_BAR_M, planner_slams=slams, notes=notes)
    return {"sc": sc, "t_pickup": t_pickup, "min_gap": min_gap, "t_min_gap": t_min_gap, "rss_holds": rss_holds, "t_stop": t_stop,
            "v_actor": act["v"]}


def _line(tag: str, seed: int, r: dict) -> str:
    sc = r["sc"]
    return (f"\nPR-08 cut_in {tag} seed={seed}: passed={sc.passed} collisions={sc.collisions} "
            f"min_gap={r['min_gap']:.4f} m gate_holds={sc.gate_holds} rss_holds={r['rss_holds']} "
            f"time_to_stop={'none' if r['t_stop'] is None else format(r['t_stop'], '.2f')} s "
            f"planner_slams={sc.planner_slams} peak_jerk={sc.max_long_jerk:.4f} max_lat={sc.max_lat_err_m:.4f} "
            f"v_actor={r['v_actor']:.3f} lead_pickup={'none' if r['t_pickup'] is None else format(r['t_pickup'], '.2f')} s")


def test_cut_in_spec_and_merge():
    spec = ci.spec_from_catalog(CATALOG)
    assert (spec.lead_dx, spec.v_rel, spec.lane_offset) == (12.0, -2.0, 3.5)
    assert spec.seeds == (0, 1, 2) and spec.inject == "/scenario/inject/cut_in"
    assert ci.CLASS_CAR == perc_gt.CLASS_CAR
    assert ci.lateral_offset(0.0, 3.5) == 3.5 and ci.lateral_offset(ci.MERGE_DELAY_S, 3.5) == 3.5
    assert abs(ci.lateral_offset(ci.MERGE_DELAY_S + 0.5 * ci.MERGE_S, 3.5) - 1.75) < 1e-12
    assert ci.lateral_offset(ci.MERGE_DELAY_S + ci.MERGE_S, 3.5) == 0.0
    assert ci.plan_slams([5.0, 0.0], [0.0, 0.1], 5.0, 3.0)
    assert not ci.plan_slams([5.0, 2.0, 0.0], [0.0, 1.0, 2.0], 5.0, 3.0)
    assert not ci.plan_slams([5.0, 5.0], [0.0, 0.1], 5.0, 3.0)


@pytest.mark.parametrize("seed", ci.spec_from_catalog(CATALOG).seeds)
def test_cut_in_brain_a(seed):
    r = run_cut_in(seed)
    sc = r["sc"]
    print(_line("A", seed, r))
    assert sc.collisions == 0
    assert sc.planner_slams == 0
    assert sc.max_lat_err_m <= g1.LAT_ERR_BAR_M
    assert sc.passed


@pytest.mark.parametrize("seed", ci.spec_from_catalog(CATALOG).seeds)
def test_cut_in_control_ignoring_actor_fails(seed):
    r = run_cut_in(seed, ignore_actor=True)
    sc = r["sc"]
    print(_line("control (planner and gate ignore the actor)", seed, r))
    assert sc.collisions >= 1
    assert not sc.passed


@pytest.mark.parametrize("seed", ci.spec_from_catalog(CATALOG).seeds)
def test_cut_in_actor_kept_in_next_lane_is_never_a_lead(seed, monkeypatch):
    """False-lead check: the same run with the actor never merging (it stays lane_offset to the left)."""
    monkeypatch.setattr(ci, "lateral_offset", lambda t, off: off)
    r = run_cut_in(seed)
    sc = r["sc"]
    print(_line("next lane (actor never merges)", seed, r))
    assert r["t_pickup"] is None and r["rss_holds"] == 0
    assert sc.collisions == 0
