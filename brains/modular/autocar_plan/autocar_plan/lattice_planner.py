"""G4 Frenet lattice planner (PR-08, mode:=lattice). Pure Python, no ROS.

Locked D27 spec (docs/design.md):
- Frenet candidate grid: N_lat in {-2, -1, 0, 1, 2} * 0.4 m and
  N_v in {0, v_cruise / 2, v_cruise} (15 candidates).
- Each candidate is rolled 64 x 0.1 s using autocar_ctrl.bicycle exact-arc
  kinematics (bicycle_step).
- Cost = -progress_m + 10 * collision + 2 * |lat_m|.
- Collision is checked against OccupancySlice and static TrackedObjects /
  PredictedObjects with HALF_W = track/2 + r_inflate. Moving actors remain
  the command gate's RSS job (never slam v=0 on cut_in).
- Minimum-cost collision-free candidate wins; if none is feasible, output a
  stop trajectory (v=0) and flag degraded=True (matching BrainHealth.degraded).
- Supports the optional Lanelet-bound stop_lines red-light ramp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from autocar_ctrl.bicycle import DELTA_MAX, L_TWIN, bicycle_step, clamp
from autocar_plan.simple_planner import (
    A_STOP,
    DT,
    HALF_W,
    N,
    STOP_FLARE_S,
    STOP_MARGIN_M,
    V_STATIC,
    StopLine,
    _arc,
    light_is_red,
    resample_centerline,
    static_xy,
)

LAT_STEPS = (-2, -1, 0, 1, 2)
LAT_STEP_M = 0.4
LAT_OFFSETS_M = tuple(k * LAT_STEP_M for k in LAT_STEPS)
COLLISION_COST = 10.0
LAT_COST_W = 2.0
LOOKAHEAD_MIN_M = 3.5
LOOKAHEAD_TIME_S = 1.0


@dataclass(frozen=True, slots=True)
class LatticeCandidate:
    lat_m: float
    v_target: float
    progress_m: float
    collision: bool
    cost: float
    traj: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LatticeResult:
    traj: NDArray[np.float64]
    degraded: bool
    selected: LatticeCandidate | None
    candidates: tuple[LatticeCandidate, ...]


def _shifted_centerline(xy: NDArray[np.float64], lat_m: float) -> NDArray[np.float64]:
    """Shift polyline xy left by lat_m (positive = left, matching StanleyPID)."""
    if abs(lat_m) < 1e-12:
        return xy
    d = np.diff(xy, axis=0)
    seg_yaw = np.arctan2(d[:, 1], d[:, 0])
    pt_yaw = np.empty(len(xy), dtype=np.float64)
    pt_yaw[:-1] = seg_yaw
    pt_yaw[-1] = seg_yaw[-1]
    nx = -np.sin(pt_yaw)
    ny = np.cos(pt_yaw)
    return np.stack([xy[:, 0] + lat_m * nx, xy[:, 1] + lat_m * ny], axis=1)


def occ_points(occ: object | None, half_w: float = HALF_W) -> tuple[NDArray[np.float64], float]:
    """Extract (M, 2) occupied map points and the collision radius to use for them.

    Accepts None, an (M, 2) array of uninflated obstacle points, or an
    OccupancySlice / Slice object (width, height, resolution, origin_x, origin_y,
    cells, optional inflate_m). Pre-inflated slices reduce the remaining radius
    to max(0, half_w - inflate_m) + cell half-diagonal.
    """
    empty = np.zeros((0, 2), dtype=np.float64)
    if occ is None:
        return empty, half_w
    if isinstance(occ, np.ndarray):
        return np.asarray(occ, dtype=np.float64).reshape(-1, 2), half_w
    w, h = int(occ.width), int(occ.height)
    res = float(occ.resolution)
    ox, oy = float(occ.origin_x), float(occ.origin_y)
    cells = np.asarray(occ.cells, dtype=np.uint8).reshape(h, w)
    jj, ii = np.nonzero(cells == 255)
    if jj.size == 0:
        return empty, half_w
    xs = ox + (ii.astype(np.float64) + 0.5) * res
    ys = oy + (jj.astype(np.float64) + 0.5) * res
    inflate = float(getattr(occ, "inflate_m", 0.0))
    radius = max(0.0, half_w - inflate) + 0.5 * res * math.sqrt(2.0) if inflate > 0.0 else half_w
    return np.stack([xs, ys], axis=1), radius


def predicted_static_xy(predicted: object | None) -> NDArray[np.float64]:
    """Map-frame points of static PredictedObjects (moving actors are gate RSS)."""
    if predicted is None:
        return np.zeros((0, 2), dtype=np.float64)
    objs = predicted.get("objects", []) if isinstance(predicted, dict) else getattr(predicted, "objects", [])
    pts: list[tuple[float, float]] = []
    for o in objs:
        raw_pts = o.get("points", []) if isinstance(o, dict) else getattr(o, "points", [])
        if not raw_pts:
            continue
        xy_list: list[tuple[float, float]] = []
        max_v = 0.0
        for p in raw_pts:
            if isinstance(p, dict):
                px = float(p.get("x", p.get("pose_map", (0.0, 0.0))[0]))
                py = float(p.get("y", p.get("pose_map", (0.0, 0.0))[1]))
                pv = abs(float(p.get("v", 0.0)))
            elif hasattr(p, "pose_map"):
                px = float(p.pose_map.position.x)
                py = float(p.pose_map.position.y)
                pv = abs(float(getattr(p, "v", 0.0)))
            else:
                px, py = float(p[0]), float(p[1])
                pv = abs(float(p[2])) if len(p) > 2 else 0.0
            xy_list.append((px, py))
            if pv > max_v:
                max_v = pv
        if len(xy_list) >= 2:
            disp = math.hypot(xy_list[-1][0] - xy_list[0][0], xy_list[-1][1] - xy_list[0][1])
            avg_v = disp / ((len(xy_list) - 1) * DT)
            max_v = max(max_v, avg_v)
        if max_v < V_STATIC:
            pts.extend(xy_list)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _roll_candidate(
    pose: tuple[float, float, float],
    centerline_xy: NDArray[np.float64],
    lat_m: float,
    v_target: float,
    v_cruise: float,
    wheelbase: float = L_TWIN,
) -> tuple[NDArray[np.float64], float]:
    """Roll one (lat_m, v_target) candidate 64 x 0.1 s with bicycle_step."""
    ref = _shifted_centerline(centerline_xy, lat_m)
    ref_s = _arc(ref)
    total = float(ref_s[-1])
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    v_roll = v_cruise if v_target <= 0.0 else v_target
    lookahead = max(LOOKAHEAD_MIN_M, LOOKAHEAD_TIME_S * v_roll)
    traj = np.empty((N, 5), dtype=np.float64)
    idx = int(np.argmin(np.hypot(ref[:, 0] - x, ref[:, 1] - y)))
    s0 = float(ref_s[idx])
    for k in range(N):
        traj[k] = (k * DT, x, y, yaw, v_target)
        if k == N - 1:
            break
        lo = max(0, idx - 4)
        hi = min(len(ref), idx + 40)
        idx = lo + int(np.argmin(np.hypot(ref[lo:hi, 0] - x, ref[lo:hi, 1] - y)))
        target_s = min(total, float(ref_s[idx]) + lookahead)
        lx = float(np.interp(target_s, ref_s, ref[:, 0]))
        ly = float(np.interp(target_s, ref_s, ref[:, 1]))
        c, s = math.cos(yaw), math.sin(yaw)
        dx = c * (lx - x) + s * (ly - y)
        dy = -s * (lx - x) + c * (ly - y)
        ld2 = dx * dx + dy * dy
        delta = 0.0 if ld2 < 1e-6 else clamp(math.atan(wheelbase * 2.0 * dy / ld2), -DELTA_MAX, DELTA_MAX)
        x, y, yaw = bicycle_step(x, y, yaw, v_roll, delta, DT, wheelbase)
    if v_target <= 0.0:
        return traj, 0.0
    end_idx = int(np.argmin(np.hypot(ref[:, 0] - traj[-1, 1], ref[:, 1] - traj[-1, 2])))
    return traj, max(0.0, float(ref_s[end_idx]) - s0)


def _hits(traj: NDArray[np.float64], pts: NDArray[np.float64], radius: float) -> bool:
    if len(pts) == 0:
        return False
    dx = traj[:, 1:2] - pts[:, 0][None, :]
    dy = traj[:, 2:3] - pts[:, 1][None, :]
    return bool(np.any(dx * dx + dy * dy < radius * radius))


def _apply_red_ramp(traj: NDArray[np.float64], stop_at_m: float) -> NDArray[np.float64]:
    out = traj.copy()
    s_q = _arc(out[:, 1:3])
    rem = np.maximum(0.0, stop_at_m - s_q)
    v_ramp = np.minimum(np.sqrt(2.0 * A_STOP * rem), rem / STOP_FLARE_S)
    out[:, 4] = np.minimum(out[:, 4], v_ramp)
    return out


def plan_lattice(
    pose: tuple[float, float, float],
    centerline_xy: NDArray[np.float64],
    v_cruise: float,
    static_pts: NDArray[np.float64],
    light_red: bool,
    *,
    occ: object | None = None,
    predicted: object | None = None,
    half_w: float = HALF_W,
    stop_at_m: float | None = None,
    wheelbase: float = L_TWIN,
) -> LatticeResult:
    """Evaluate the 5x3 Frenet lattice and return the minimum-cost feasible trajectory."""
    occ_pts, occ_r = occ_points(occ, half_w)
    pred_pts = predicted_static_xy(predicted)
    if len(pred_pts) > 0:
        all_static = np.vstack([static_pts, pred_pts]) if len(static_pts) > 0 else pred_pts
    else:
        all_static = static_pts

    v_grid = (0.0, 0.5 * v_cruise, v_cruise)
    candidates: list[LatticeCandidate] = []
    for lat_m in LAT_OFFSETS_M:
        for v_target in v_grid:
            traj, prog = _roll_candidate(pose, centerline_xy, lat_m, v_target, v_cruise, wheelbase)
            hit = _hits(traj, all_static, half_w) or _hits(traj, occ_pts, occ_r)
            cost = -prog + (COLLISION_COST if hit else 0.0) + LAT_COST_W * abs(lat_m)
            candidates.append(LatticeCandidate(lat_m, v_target, prog, hit, cost, traj))

    feasible = [c for c in candidates if not c.collision]
    if not feasible:
        stop_traj = resample_centerline(centerline_xy, v_cruise)
        stop_traj[:, 4] = 0.0
        return LatticeResult(stop_traj, True, None, tuple(candidates))

    best = min(feasible, key=lambda c: c.cost)
    traj = best.traj.copy()
    if light_red:
        traj[:, 4] = 0.0
    elif stop_at_m is not None:
        traj = _apply_red_ramp(traj, stop_at_m)
    return LatticeResult(traj, False, best, tuple(candidates))


class LatticePlanner:
    """Closed-loop Frenet lattice planner (mode:=lattice) with stop-line support."""

    def __init__(
        self,
        lane_xy: NDArray[np.float64],
        lanelet_id: int,
        v_cruise: float,
        half_w: float = HALF_W,
        closed: bool = True,
        stop_lines: list[StopLine] | None = None,
        wheelbase: float = L_TWIN,
    ) -> None:
        lane = np.asarray(lane_xy, dtype=np.float64)
        if closed and np.hypot(*(lane[-1] - lane[0])) < 1e-6:
            lane = lane[:-1]
        self.lane = lane
        self.closed = closed
        self.lanelet_id = lanelet_id
        self.v_cruise = v_cruise
        self.half_w = half_w
        self.wheelbase = wheelbase
        self.idx: int | None = None
        ds = np.linalg.norm(np.diff(lane, axis=0), axis=1)
        self._ds = float(np.mean(ds))
        self.stop_lines = None if stop_lines is None else list(stop_lines)
        self._s = _arc(lane)
        self._lap = float(self._s[-1] + (np.hypot(*(lane[0] - lane[-1])) if closed else 0.0))
        self.degraded = False
        self.last_result: LatticeResult | None = None

    def _locate(self, x: float, y: float, window_m: float = 10.0) -> int:
        m = len(self.lane)
        if self.idx is None:
            cand = np.arange(m)
        else:
            w = int(math.ceil(window_m / self._ds))
            cand = (self.idx + np.arange(-w, w + 1)) % m if self.closed else np.clip(
                self.idx + np.arange(-w, w + 1), 0, m - 1
            )
        d = np.hypot(self.lane[cand, 0] - x, self.lane[cand, 1] - y)
        self.idx = int(cand[int(np.argmin(d))])
        return self.idx

    def lane_ahead(self, x: float, y: float) -> NDArray[np.float64]:
        i = self._locate(x, y)
        need = int(math.ceil(self.v_cruise * DT * (N - 1) / self._ds)) + 8
        m = len(self.lane)
        if self.closed:
            idx = (i + np.arange(need)) % m
        else:
            idx = np.arange(i, min(i + need, m))
        return self.lane[idx]

    def _red_stop_at(self, ahead_m: float, lights: dict) -> float | None:
        here = float(self._s[self.idx])
        best = None
        for ln in self.stop_lines:
            if ln.lanelet_id != self.lanelet_id or not light_is_red(lights, ln.lanelet_id):
                continue
            d = (ln.s - here) % self._lap if self.closed else ln.s - here
            if 0.0 <= d <= ahead_m and (best is None or d < best):
                best = d
        return None if best is None else best - STOP_MARGIN_M

    def step(
        self,
        pose: tuple[float, float, float],
        tracked: dict,
        lights: dict,
        *,
        occ: object | None = None,
        predicted: object | None = None,
    ) -> NDArray[np.float64]:
        ahead = self.lane_ahead(pose[0], pose[1])
        if self.stop_lines is None:
            res = plan_lattice(
                pose,
                ahead,
                self.v_cruise,
                static_xy(tracked),
                light_is_red(lights, self.lanelet_id),
                occ=occ,
                predicted=predicted,
                half_w=self.half_w,
                wheelbase=self.wheelbase,
            )
        else:
            res = plan_lattice(
                pose,
                ahead,
                self.v_cruise,
                static_xy(tracked),
                False,
                occ=occ,
                predicted=predicted,
                half_w=self.half_w,
                stop_at_m=self._red_stop_at(float(_arc(ahead)[-1]), lights),
                wheelbase=self.wheelbase,
            )
        self.degraded = res.degraded
        self.last_result = res
        return res.traj
