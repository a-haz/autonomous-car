"""Shared scenario scorer (PR-08, first slice). Pure Python, no ROS, no Isaac.

ScenarioScore and evaluate are the Reference Code section 6 sketch in
docs/design.md, unchanged. score_run builds a ScenarioScore from a recorded
run of the bicycle twin (one Sample per control tick), the same way for every
brain:

- collisions: the sum of per-tick contacts recorded with the run;
- gate_holds: ticks whose command gate verdict was "hold" (0 when the run
  had no gate in the loop);
- max_lat_err_m: the larger of the rear axle (base_link) and front axle
  distances to the reference path, tracked along the path in a station
  window so the figure-8 crossing cannot snap onto the other branch;
- max_long_jerk: the largest |jerk| from the recorded speed, by finite
  difference (accel between samples, then jerk between accel midpoints);
- time_s: time of the last sample minus the first;
- loc_lost_unheld: ticks where loc health (what the supervisor is fed) is
  bad and the supervisor state is still RUNNING;
- red_light_violations: crossings of a stop line (line_d going from < 0 to
  >= 0 between two samples) while that line's lanelet is RED at either sample.

cut_in has no injector yet; score_run adds a note saying so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ScenarioScore:
    scenario_id: str
    brain: str                 # "A" | "B" | "C"
    seed: int
    passed: bool
    collisions: int
    red_light_violations: int
    loc_lost_unheld: int       # loc died and supervisor was still RUNNING
    gate_holds: int
    max_lat_err_m: float
    max_long_jerk: float
    time_s: float
    disengage_reason: str
    notes: list[str] = field(default_factory=list)
    excursion_m: float | None = None  # catalog lost_loc check, set by the lost_loc scenario
    planner_slams: int | None = None  # catalog cut_in check, set by the cut_in scenario


def evaluate(raw: ScenarioScore, *, max_lat: float, max_jerk: float) -> ScenarioScore:
    raw.passed = (
        raw.collisions == 0
        and raw.red_light_violations == 0
        and raw.loc_lost_unheld == 0
        and raw.max_lat_err_m <= max_lat
        and raw.max_long_jerk <= max_jerk
        and raw.disengage_reason in {"", "goal"}
    )
    return raw


INJECTORS_NOTE = "cut_in is not scored because the cut_in injector is not in yet"


@dataclass(slots=True)
class Sample:
    """One control tick of a recorded run: rear axle pose, speed, what happened."""
    t: float
    x: float
    y: float
    yaw: float
    v: float
    contacts: int = 0
    gate_verdict: str = ""     # "pass" | "clip" | "hold", "" when no gate in the loop
    sup_state: str = ""        # supervisor state name this tick, "" when no supervisor in the loop
    loc_ok: bool = True        # loc health as fed to the supervisor this tick
    line_d: float | None = None  # front axle station minus the stop line station, m (< 0 before it)
    line_red: bool = False       # the stop line's lanelet is RED on /map/lights this tick


def _seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx, aby = bx - ax, by - ay
    u = ((px - ax) * abx + (py - ay) * aby) / max(abx * abx + aby * aby, 1e-12)
    u = min(1.0, max(0.0, u))
    return math.hypot(px - (ax + u * abx), py - (ay + u * aby))


class PathTracker:
    """Distance from a point to a polyline, tracked along it in a station window."""

    def __init__(self, path: list[tuple[float, float]], *, closed: bool, start_idx: int | None = None,
                 window_m: float = 10.0) -> None:
        if len(path) < 2:
            raise ValueError("reference path needs at least 2 points")
        self.path, self.closed, self.m = [(float(x), float(y)) for x, y in path], closed, len(path)
        ds = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.path, self.path[1:])) / (self.m - 1)
        self.w = max(1, int(round(window_m / ds)))
        self.idx = start_idx

    def _pt(self, i: int) -> tuple[float, float] | None:
        if self.closed:
            return self.path[i % self.m]
        return self.path[i] if 0 <= i < self.m else None

    def __call__(self, x: float, y: float) -> float:
        if self.idx is None:
            cand = range(self.m)
        else:
            cand = range(self.idx - self.w, self.idx + self.w + 1)
        best_i, best_d = None, math.inf
        for i in cand:
            p = self._pt(i)
            if p is None:
                continue
            d = math.hypot(p[0] - x, p[1] - y)
            if d < best_d:
                best_i, best_d = i, d
        self.idx = best_i % self.m if self.closed else best_i
        out = math.inf
        for k in (-1, 0):
            a, b = self._pt(self.idx + k), self._pt(self.idx + k + 1)
            if a is not None and b is not None:
                out = min(out, _seg_dist(x, y, a[0], a[1], b[0], b[1]))
        return out


def long_jerk(samples: list[Sample]) -> list[float]:
    """Jerk between accel midpoints; accel is the speed difference between samples."""
    t = [s.t for s in samples]
    v = [s.v for s in samples]
    acc = [(v[k + 1] - v[k]) / (t[k + 1] - t[k]) for k in range(len(v) - 1)]
    mid = [0.5 * (t[k] + t[k + 1]) for k in range(len(t) - 1)]
    return [(acc[k + 1] - acc[k]) / (mid[k + 1] - mid[k]) for k in range(len(acc) - 1)]


def red_light_crossings(samples: list[Sample]) -> int:
    """Stop line crossings while its lanelet is RED."""
    n = 0
    for a, b in zip(samples, samples[1:]):
        if a.line_d is None or b.line_d is None:
            continue
        if a.line_d < 0.0 <= b.line_d and (a.line_red or b.line_red):
            n += 1
    return n


def score_run(samples: list[Sample], path: list[tuple[float, float]], *, scenario_id: str, brain: str, seed: int,
              wheelbase_m: float, disengage_reason: str, closed: bool = True,
              start_idx: int | None = None) -> ScenarioScore:
    """ScenarioScore of a recorded bicycle twin run (not yet evaluated: passed is False)."""
    if len(samples) < 3:
        raise ValueError(f"a recorded run needs at least 3 samples, got {len(samples)}")
    rear = PathTracker(path, closed=closed, start_idx=start_idx)
    front = PathTracker(path, closed=closed, start_idx=start_idx)
    max_rear = max_front = 0.0
    for s in samples:
        max_rear = max(max_rear, rear(s.x, s.y))
        max_front = max(max_front, front(s.x + wheelbase_m * math.cos(s.yaw), s.y + wheelbase_m * math.sin(s.yaw)))
    jerk = long_jerk(samples)
    gated = any(s.gate_verdict for s in samples)
    notes = [f"max_lat_rear_m={max_rear:.6f}", f"max_lat_front_m={max_front:.6f}", INJECTORS_NOTE]
    if not gated:
        notes.append("no command gate in this run, gate_holds counts nothing")
    return ScenarioScore(
        scenario_id=scenario_id, brain=brain, seed=seed, passed=False,
        collisions=sum(s.contacts for s in samples), red_light_violations=red_light_crossings(samples),
        loc_lost_unheld=sum((not s.loc_ok) and s.sup_state == "RUNNING" for s in samples),
        gate_holds=sum(s.gate_verdict == "hold" for s in samples),
        max_lat_err_m=max(max_rear, max_front), max_long_jerk=max(abs(j) for j in jerk) if jerk else 0.0,
        time_s=samples[-1].t - samples[0].t, disengage_reason=disengage_reason, notes=notes)


@dataclass(frozen=True, slots=True)
class Catalog:
    site: str
    seeds: tuple[int, ...]
    scenario_ids: tuple[str, ...]
    params: dict[str, dict[str, float]] = field(default_factory=dict)
    inject: dict[str, str] = field(default_factory=dict)


def load_catalog(path: str | Path) -> Catalog:
    """site, seeds and scenario ids from scenarios/catalog.yaml.

    A small reader for this file's layout (top-level `key: value` lines,
    `- id: name` list items, and per scenario `inject: /service` and a flow map
    `params: { key: number, ... }`) so the scorer needs no YAML dependency.
    """
    site, seeds, ids = "", None, []
    params: dict[str, dict[str, float]] = {}
    inject: dict[str, str] = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line[0].isspace():
            key, _, val = line.partition(":")
            val = val.strip()
            if key == "site":
                site = val
            elif key == "seeds":
                if not (val.startswith("[") and val.endswith("]")):
                    raise ValueError(f"seeds must be a flow list, got {val!r}")
                seeds = tuple(int(s) for s in val[1:-1].split(",") if s.strip())
            continue
        item = line.strip()
        if item.startswith("- id:"):
            ids.append(item[len("- id:"):].strip())
            params[ids[-1]] = {}
        elif ids and item.startswith("inject:"):
            inject[ids[-1]] = item[len("inject:"):].strip()
        elif ids and item.startswith("params:"):
            body = item[len("params:"):].strip()
            if not (body.startswith("{") and body.endswith("}")):
                raise ValueError(f"params must be a flow map, got {body!r}")
            for kv in body[1:-1].split(","):
                if kv.strip():
                    k, _, v = kv.partition(":")
                    params[ids[-1]][k.strip()] = float(v)
    if not seeds or not ids:
        raise ValueError(f"{path}: catalog needs seeds and at least one scenario id")
    return Catalog(site, seeds, tuple(ids), params, inject)
