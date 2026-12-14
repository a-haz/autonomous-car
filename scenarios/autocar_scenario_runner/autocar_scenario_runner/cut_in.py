"""cut_in catalog scenario (PR-08). Pure Python, no ROS, no Isaac.

/scenario/inject/cut_in puts one CAR actor into the GT perception stub
lead_dx metres ahead of the car along the lane (from base_link, the rear
axle, as the gate measures dx), lane_offset metres to the left, moving
along the lane at the car's speed plus v_rel. Merge timing (fixed here, not
in the catalog): the actor holds its offset for MERGE_DELAY_S after it
appears, then moves into the car's lane over MERGE_S with a half-cosine
lateral profile, and stays in the lane at constant speed afterwards.

Catalog pass: "gate RSS HOLD allowed; planner must not slam v=0 on any
nearby actor". A planner slam is a plan, made while the actor exists, whose
speed reaches 0 sooner than v_ego / a_hold (the gate's comfort hold, 3.0
m/s^2); planner_slams counts them. The run loop is the caller's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from autocar_scenario_runner.score import INJECTORS_NOTE, Sample, ScenarioScore, evaluate, load_catalog, score_run

SCENARIO_ID = "cut_in"
CLASS_CAR = 1  # autocar_msgs classification, as in autocar_perc_gt.stub
ACTOR_L, ACTOR_W, ACTOR_H = 4.5, 1.8, 1.5
MERGE_DELAY_S = 1.0
MERGE_S = 3.0


@dataclass(frozen=True, slots=True)
class CutInSpec:
    inject: str
    lead_dx: float
    v_rel: float
    lane_offset: float
    seeds: tuple[int, ...]


def spec_from_catalog(path: str | Path) -> CutInSpec:
    cat = load_catalog(path)
    if SCENARIO_ID not in cat.scenario_ids:
        raise ValueError(f"{path}: no {SCENARIO_ID} scenario")
    p = cat.params.get(SCENARIO_ID, {})
    try:
        dx, vr, off = float(p["lead_dx"]), float(p["v_rel"]), float(p["lane_offset"])
    except KeyError as e:
        raise ValueError(f"{path}: {SCENARIO_ID} needs params.{e.args[0]}") from None
    return CutInSpec(cat.inject.get(SCENARIO_ID, ""), dx, vr, off, cat.seeds)


def lateral_offset(t_since_spawn: float, lane_offset: float) -> float:
    """Actor offset left of the lane centerline, m."""
    u = (t_since_spawn - MERGE_DELAY_S) / MERGE_S
    if u <= 0.0:
        return lane_offset
    if u >= 1.0:
        return 0.0
    return lane_offset * 0.5 * (1.0 + math.cos(math.pi * u))


def plan_slams(traj_v: list[float], traj_t: list[float], v_ego: float, a_hold: float) -> bool:
    """True if the plan reaches v = 0 sooner than v_ego / a_hold."""
    for t, v in zip(traj_t, traj_v):
        if v <= 0.0:
            return t < v_ego / a_hold - 1e-9
    return False


def score_cut_in(samples: list[Sample], path: list[tuple[float, float]], *, brain: str, seed: int,
                 wheelbase_m: float, start_idx: int | None, max_lat: float, planner_slams: int,
                 notes: list[str], closed: bool = True) -> ScenarioScore:
    """Pass: 0 collisions, 0 planner slams, lateral bar. Gate holds and their jerk are allowed."""
    sc = score_run(samples, path, scenario_id=SCENARIO_ID, brain=brain, seed=seed, wheelbase_m=wheelbase_m,
                   disengage_reason="", closed=closed, start_idx=start_idx)
    sc.notes = [n for n in sc.notes if n != INJECTORS_NOTE] + notes
    sc.planner_slams = planner_slams
    evaluate(sc, max_lat=max_lat, max_jerk=math.inf)
    sc.passed = sc.passed and planner_slams == 0
    return sc
