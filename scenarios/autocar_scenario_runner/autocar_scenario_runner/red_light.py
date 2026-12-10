"""red_light catalog scenario (PR-08). Pure Python, no ROS, no Isaac.

/scenario/inject/red_light sets /map/lights for one lanelet_id to RED. The
catalog gives t_to_line_s; the line itself comes from the map's stop line
table (maps/figure8_v0/stop_lines.csv). Catalog pass: "planner binds
/map/lights by lanelet_id".

LightTable is what /map/lights carries: lanelet_id to light state.
RedLightInjector sets the line's lanelet RED once the front axle is
t_to_line_s from the line at the current speed, and back to GREEN once the
car has been stopped for RED_HOLD_S, or RED_MAX_S after RED if it never
stops. The closed loop the car runs on is the caller's (as for lost_loc);
it records line_d and line_red on each Sample.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from autocar_scenario_runner.score import Sample, ScenarioScore, evaluate, load_catalog, score_run

SCENARIO_ID = "red_light"
# autocar_msgs light states, as in autocar_perc_gt.stub (a test checks they agree).
LIGHT_RED = 1
LIGHT_GREEN = 3
# Scenario timing not in the catalog: RED until the car has been stopped this
# long, or this long after RED at most; "stopped" is under V_STOPPED.
RED_HOLD_S = 2.0
RED_MAX_S = 10.0
V_STOPPED = 0.05


@dataclass(frozen=True, slots=True)
class RedLightSpec:
    inject: str
    t_to_line_s: float
    seeds: tuple[int, ...]


def spec_from_catalog(path: str | Path) -> RedLightSpec:
    cat = load_catalog(path)
    if SCENARIO_ID not in cat.scenario_ids:
        raise ValueError(f"{path}: no {SCENARIO_ID} scenario")
    t = cat.params.get(SCENARIO_ID, {}).get("t_to_line_s")
    if t is None or not t > 0.0:
        raise ValueError(f"{path}: {SCENARIO_ID} needs params.t_to_line_s > 0")
    return RedLightSpec(cat.inject.get(SCENARIO_ID, ""), float(t), cat.seeds)


class LightTable:
    """/map/lights: light state per lanelet_id."""

    def __init__(self) -> None:
        self.state: dict[int, int] = {}

    def set(self, lanelet_id: int, light_state: int) -> None:
        self.state[int(lanelet_id)] = int(light_state)

    def is_red(self, lanelet_id: int) -> bool:
        return self.state.get(int(lanelet_id)) == LIGHT_RED

    def msg(self) -> dict:
        return {"lights": [{"lanelet_id": k, "light_state": v} for k, v in sorted(self.state.items())]}


class RedLightInjector:
    def __init__(self, table: LightTable, lanelet_id: int, t_to_line_s: float) -> None:
        self.table, self.lanelet_id, self.t_to_line_s = table, int(lanelet_id), float(t_to_line_s)
        self.t_red: float | None = None
        self.t_green: float | None = None
        self._stopped_s = 0.0

    def update(self, t: float, line_d: float, v: float, dt: float) -> None:
        if self.t_red is None:
            if line_d < 0.0 and v > V_STOPPED and -line_d <= v * self.t_to_line_s:
                self.t_red = t
                self.table.set(self.lanelet_id, LIGHT_RED)
            return
        if self.t_green is not None:
            return
        self._stopped_s = self._stopped_s + dt if v < V_STOPPED else 0.0
        if self._stopped_s >= RED_HOLD_S - 1e-9 or t - self.t_red >= RED_MAX_S - 1e-9:
            self.t_green = t
            self.table.set(self.lanelet_id, LIGHT_GREEN)


class PathStation:
    """Arc-length station of a point on a polyline, tracked in a window."""

    def __init__(self, path: list[tuple[float, float]], *, closed: bool, start_idx: int, window: int = 40) -> None:
        self.p = [(float(x), float(y)) for x, y in path]
        self.closed, self.m, self.idx, self.w = closed, len(self.p), start_idx, window
        self.s = [0.0]
        for a, b in zip(self.p, self.p[1:]):
            self.s.append(self.s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.lap = self.s[-1] + (math.hypot(self.p[0][0] - self.p[-1][0], self.p[0][1] - self.p[-1][1]) if closed else 0.0)

    def __call__(self, x: float, y: float) -> float:
        rng = [(self.idx + k) % self.m if self.closed else self.idx + k for k in range(-self.w, self.w + 1)]
        rng = [i for i in rng if 0 <= i < self.m]
        self.idx = min(rng, key=lambda i: (self.p[i][0] - x) ** 2 + (self.p[i][1] - y) ** 2)
        best = None
        for j in (self.idx - 1, self.idx):
            if not self.closed and (j < 0 or j + 1 >= self.m):
                continue
            a, b = self.p[j % self.m], self.p[(j + 1) % self.m]
            sx, sy = b[0] - a[0], b[1] - a[1]
            seg2 = sx * sx + sy * sy
            u = 0.0 if seg2 < 1e-12 else min(1.0, max(0.0, ((x - a[0]) * sx + (y - a[1]) * sy) / seg2))
            d = math.hypot(x - a[0] - u * sx, y - a[1] - u * sy)
            if best is None or d < best[0]:
                best = (d, self.s[j % self.m] + u * math.sqrt(seg2))
        return best[1] % self.lap if self.closed else best[1]

    def offset(self, station: float, line_s: float) -> float:
        """station - line_s, wrapped to [-lap/2, lap/2) on a closed path."""
        d = station - line_s
        if self.closed:
            d = (d + 0.5 * self.lap) % self.lap - 0.5 * self.lap
        return d


def score_red_light(samples: list[Sample], path: list[tuple[float, float]], *, brain: str, seed: int,
                    wheelbase_m: float, start_idx: int | None, max_lat: float, max_jerk: float,
                    disengage_reason: str = "", closed: bool = True) -> ScenarioScore:
    sc = score_run(samples, path, scenario_id=SCENARIO_ID, brain=brain, seed=seed, wheelbase_m=wheelbase_m,
                   disengage_reason=disengage_reason, closed=closed, start_idx=start_idx)
    stop = next((s for s in samples if s.line_red and s.v < V_STOPPED and s.line_d is not None and s.line_d < 0.0), None)
    sc.notes.append("stop_gap_m=" + ("none" if stop is None else f"{-stop.line_d:.4f}"))
    evaluate(sc, max_lat=max_lat, max_jerk=max_jerk)
    return sc
