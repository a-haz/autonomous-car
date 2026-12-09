"""lost_loc catalog scenario (PR-08). Pure Python, no ROS, no Isaac.

/scenario/inject/loc_drop mutes GNSS (NDT too, once it is fused) for the
catalog's duration_s. Catalog pass: "DEGRADED or HOLD; never stay RUNNING;
excursion < 1.0 m".

This module holds the scenario: its spec from scenarios/catalog.yaml and its
score. The closed loop it runs on (GT/INS stub, centerline planner,
StanleyPID, command gate with the supervisor, bicycle twin) is the one
test_g2_loc_drop.py builds; the caller records one Sample per control tick
of that loop (true rear axle state at the start of the tick, supervisor
state, loc health fed to the supervisor, gate verdict) and hands it here.
Keeping the loop out of this package means it needs no dependency on the
loc, planner, controller or twin packages.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from autocar_scenario_runner.score import (
    PathTracker,
    Sample,
    ScenarioScore,
    evaluate,
    load_catalog,
    score_run,
)

SCENARIO_ID = "lost_loc"
EXCURSION_BAR_M = 1.0  # catalog pass: "excursion < 1.0 m"
HELD_STATES = ("DEGRADED", "HOLD")


@dataclass(frozen=True, slots=True)
class LostLocSpec:
    inject: str
    duration_s: float
    seeds: tuple[int, ...]


def spec_from_catalog(path: str | Path) -> LostLocSpec:
    cat = load_catalog(path)
    if SCENARIO_ID not in cat.scenario_ids:
        raise ValueError(f"{path}: no {SCENARIO_ID} scenario")
    duration = cat.params.get(SCENARIO_ID, {}).get("duration_s")
    if duration is None or not duration > 0.0:
        raise ValueError(f"{path}: {SCENARIO_ID} needs params.duration_s > 0")
    return LostLocSpec(cat.inject.get(SCENARIO_ID, ""), float(duration), cat.seeds)


def excursion(samples: list[Sample], path: list[tuple[float, float]], *, t_inject_s: float,
              start_idx: int | None, closed: bool = True) -> float:
    """Max distance of the true rear axle to the reference path from the injection on."""
    track = PathTracker(path, closed=closed, start_idx=start_idx)
    worst = 0.0
    for s in samples:
        d = track(s.x, s.y)  # tracked from the start so the station window follows the car
        if s.t >= t_inject_s - 1e-9:
            worst = max(worst, d)
    return worst


def score_lost_loc(samples: list[Sample], path: list[tuple[float, float]], *, brain: str, seed: int,
                   wheelbase_m: float, t_inject_s: float, start_idx: int | None, max_lat: float,
                   max_jerk: float, disengage_reason: str = "", closed: bool = True) -> ScenarioScore:
    """Shared score plus the catalog check: held at some point after the drop, excursion under 1.0 m."""
    sc = score_run(samples, path, scenario_id=SCENARIO_ID, brain=brain, seed=seed, wheelbase_m=wheelbase_m,
                   disengage_reason=disengage_reason, closed=closed, start_idx=start_idx)
    sc.excursion_m = excursion(samples, path, t_inject_s=t_inject_s, start_idx=start_idx, closed=closed)
    after = [s for s in samples if s.t >= t_inject_s - 1e-9]
    held = [s.t - t_inject_s for s in after if s.sup_state in HELD_STATES]
    states = sorted({s.sup_state for s in after})
    sc.notes.append(f"states_after_inject={','.join(states)}")
    sc.notes.append("held_s_after_inject=" + (f"{held[0]:.2f}..{held[-1]:.2f}" if held else "none"))
    evaluate(sc, max_lat=max_lat, max_jerk=max_jerk)
    sc.passed = sc.passed and bool(held) and sc.excursion_m < EXCURSION_BAR_M
    return sc
