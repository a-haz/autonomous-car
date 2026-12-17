# cage/autocar_command_gate/autocar_command_gate/gate.py
"""RSS + occupancy hold + rate/jerk clamp. Frozen 50 Hz. Miss → HOLD."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

LEAD_CLASSES = {1, 2, 3, 4}  # CAR TRUCK PED CYCLIST


@dataclass(frozen=True, slots=True)
class GateParams:
    a_min_brake_rear: float = 6.0
    a_max_brake_front: float = 8.0
    a_max_accel: float = 2.5
    a_hold: float = 3.0
    rho_s: float = 0.40
    steer_rate_max: float = 0.50
    jerk_max: float = 5.0
    inflate_m: float = 0.05
    horizon_s: float = 1.5
    dt: float = 0.02
    stale_s: float = 0.080
    v_degrade: float = 4.0
    track_m: float = 1.55
    r_inflate: float = 0.30
    # Ego footprint ahead of base_link (rear axle): the L x track chassis rectangle,
    # so the front bumper is L = 2.70 m (twin) ahead of base_link. RSS gap offsets live here.
    ego_front_m: float = 2.70


@dataclass(slots=True)
class Cmd:
    stamp_s: float
    steer: float
    accel: float
    hold: bool
    seq: int
    source: str


@dataclass(slots=True)
class Lead:
    dx: float          # base_link to the lead's center, along heading
    v_rel: float
    v_ego: float
    v_lead: float
    gap: float | None = None  # ego front bumper to the lead's rear edge; RSS uses it when set


def bumper_gap(dx_center: float, lead_length_m: float, p: GateParams) -> float:
    """Longitudinal gap from ego's front bumper to the lead's rear edge, m (0 when touching)."""
    return dx_center - (p.ego_front_m + 0.5 * lead_length_m)


def footprint_in_corridor(dy_center: float, rel_yaw: float, length_m: float, width_m: float,
                          p: GateParams) -> bool:
    """True if any part of an object's footprint is inside the corridor's lateral bound.

    dy_center is the object's center offset across ego heading and rel_yaw its yaw
    relative to ego heading. The rectangle's half extent across ego heading is
    0.5 * length * |sin(rel_yaw)| + 0.5 * width * |cos(rel_yaw)|; the corridor's
    half width is 0.5 * track_m + r_inflate. A point (length = width = 0) is
    inside when its center is.
    """
    half = 0.5 * p.track_m + p.r_inflate
    reach = 0.5 * length_m * abs(math.sin(rel_yaw)) + 0.5 * width_m * abs(math.cos(rel_yaw))
    return abs(dy_center) - reach <= half


def path_lateral(path_xy: NDArray[np.float64], ox: float, oy: float) -> tuple[float, float]:
    """Signed lateral offset (left positive) of a point from a planned path, and the path yaw there.

    path_xy is the planned path in the map frame, in driving order. The nearest
    segment wins; the first segment extends backwards and the last forwards, so
    a point beside the path just past either end still gets a lateral offset.
    On an arc the polyline bends with the road, so the offset is the distance
    across the lane, not across the ego heading.
    """
    pts = np.asarray(path_xy, dtype=np.float64)
    n = len(pts) - 1
    best: tuple[float, float, float] | None = None
    for i in range(n):
        ax, ay = pts[i]
        sx, sy = pts[i + 1] - pts[i]
        seg2 = sx * sx + sy * sy
        if seg2 < 1e-12:
            continue
        u = ((ox - ax) * sx + (oy - ay) * sy) / seg2
        lo = -math.inf if i == 0 else 0.0
        hi = math.inf if i == n - 1 else 1.0
        u = min(hi, max(lo, u))
        px, py = ax + u * sx, ay + u * sy
        d2 = (ox - px) ** 2 + (oy - py) ** 2
        if best is None or d2 < best[0]:
            seg = math.sqrt(seg2)
            best = (d2, (sx * (oy - ay) - sy * (ox - ax)) / seg, math.atan2(sy, sx))
    if best is None:
        raise ValueError("path needs two distinct points")
    return best[1], best[2]


def _rss_gap(lead: Lead) -> float:
    return lead.dx if lead.gap is None else lead.gap


def rss_dmin(v_r: float, v_f: float, p: GateParams) -> float:
    """RSS Rule 1: rear uses a_min_brake_rear, front uses a_max_brake_front."""
    a_min_r = p.a_min_brake_rear
    a_max_f = p.a_max_brake_front
    a_max_a = p.a_max_accel
    rho = p.rho_s
    term_r = v_r * rho + 0.5 * a_max_a * rho * rho
    term_r += (v_r + rho * a_max_a) ** 2 / (2.0 * a_min_r)
    term_f = (v_f * v_f) / (2.0 * a_max_f)
    return max(0.0, term_r - term_f)


def slice_to_xy(slice_msg: object) -> NDArray[np.float32]:
    """OccupancySlice raster → (N,2) map-frame occupied centroids."""
    w, h = int(slice_msg.width), int(slice_msg.height)
    res = float(slice_msg.resolution)
    ox, oy = float(slice_msg.origin_x), float(slice_msg.origin_y)
    cells = np.asarray(slice_msg.cells, dtype=np.uint8).reshape(h, w)
    jj, ii = np.nonzero(cells == 255)
    if jj.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    xs = ox + (ii.astype(np.float32) + 0.5) * res
    ys = oy + (jj.astype(np.float32) + 0.5) * res
    return np.stack([xs, ys], axis=1)


def occupancy_hit(
    occ_xy: NDArray[np.float32],
    pose_xyyaw: tuple[float, float, float],
    v: float,
    p: GateParams,
    cell_m: float = 0.0,
) -> bool:
    """True if any occupied point intersects the constant-decel envelope (epsilon only).

    The envelope is the straight braking path along the heading, out to where the
    car is after horizon_s (or stops) at a_min_brake_rear. The test is the exact
    centroid-to-segment distance, so nothing slips between samples. Cells are
    already inflated upstream; ``cell_m`` (the slice resolution) only widens the
    epsilon to the cell half-diagonal, because a path along a cell edge is
    0.5 * cell_m from every centroid.
    """
    if occ_xy.size == 0 or v <= 0.05:
        return False
    x, y, yaw = pose_xyyaw
    c, s = math.cos(yaw), math.sin(yaw)
    decel = p.a_min_brake_rear
    t = min(p.horizon_s, v / decel)
    reach = v * t - 0.5 * decel * t * t
    rx = occ_xy[:, 0].astype(np.float64) - x
    ry = occ_xy[:, 1].astype(np.float64) - y
    along = np.clip(rx * c + ry * s, 0.0, reach)
    d2 = (rx - along * c) ** 2 + (ry - along * s) ** 2
    eps = max(p.inflate_m, cell_m * math.sqrt(0.5))
    return bool(np.any(d2 < eps * eps))


def select_lead(
    objects: list[tuple[int, float, float]],
    pose_xyyaw: tuple[float, float, float],
    v_ego: float,
    p: GateParams,
    v_leads: list[float] | None = None,
    lengths: list[float] | None = None,
    widths: list[float] | None = None,
    yaws: list[float] | None = None,
    path_xy: NDArray[np.float64] | None = None,
) -> Lead | None:
    """Closest CLASS_CAR/TRUCK/PED/CYCLIST in the 1.5 s corridor ahead of the front bumper.

    Distances along heading are bumper to bumper; the returned Lead carries the bumper-to-bumper gap (bumper_gap) with the
    object's length from ``lengths`` (0, a point, when not given). An object is in
    the corridor once any part of its footprint is (footprint_in_corridor, with
    ``widths`` and map-frame ``yaws``; width 0 and yaw along ego heading when not given).
    With ``path_xy`` (the active brain's planned path, map frame) the corridor follows
    that path: the lateral offset and relative yaw come from path_lateral, so a car
    in the next lane on a curve stays outside. Without it the corridor is the
    straight strip along ego heading.
    """
    x, y, yaw = pose_xyyaw
    c, s = np.cos(yaw), np.sin(yaw)
    horizon = max(v_ego, 0.1) * p.horizon_s
    best: Lead | None = None
    best_dx = 1e9
    for i, (cls, ox, oy) in enumerate(objects):
        if cls not in LEAD_CLASSES:
            continue
        dx = c * (ox - x) + s * (oy - y)
        dy = -s * (ox - x) + c * (oy - y)
        length = 0.0 if lengths is None else float(lengths[i])
        gap = bumper_gap(dx, length, p)
        # The corridor runs horizon metres ahead of the front bumper, like the RSS gap.
        width = 0.0 if widths is None else float(widths[i])
        obj_yaw = yaw if yaws is None else float(yaws[i])
        if path_xy is None:
            lat, rel_yaw = dy, obj_yaw - yaw
        else:
            lat, path_yaw = path_lateral(path_xy, ox, oy)
            rel_yaw = obj_yaw - path_yaw
        if dx < 0.0 or gap > horizon or not footprint_in_corridor(lat, rel_yaw, length, width, p):
            continue
        if gap < best_dx:
            best_dx = gap
            v_lead = 0.0 if v_leads is None else v_leads[i]
            best = Lead(dx=dx, v_rel=v_lead - v_ego, v_ego=v_ego, v_lead=v_lead, gap=gap)
    return best


@dataclass(slots=True)
class GateOut:
    cmd: Cmd
    verdict: str
    reason: str


class CommandGate:
    def __init__(self, params: GateParams | None = None) -> None:
        self.p = params or GateParams()
        self._last = Cmd(0.0, 0.0, 0.0, True, 0, "gate")

    def tick(
        self,
        now_s: float,
        incoming: Cmd | None,
        supervisor_state: str,
        lead: Lead | None,
        occ_xy: NDArray[np.float32],
        pose_xyyaw: tuple[float, float, float],
        v_ego: float,
        collision: bool,
        occ_cell_m: float = 0.0,
    ) -> GateOut:
        seq = (self._last.seq + 1) & 0xFFFFFFFF  # VehicleCommand.seq is uint32
        comfort = Cmd(now_s, self._last.steer, -self.p.a_hold, True, seq, "gate")
        panic = Cmd(now_s, self._last.steer, -self.p.a_min_brake_rear, True, seq, "gate")
        if collision or supervisor_state == "ESTOP":
            self._last = panic
            return GateOut(panic, "hold", "collision" if collision else "supervisor")
        if supervisor_state not in {"RUNNING", "DEGRADED"}:
            self._last = comfort
            return GateOut(comfort, "hold", "supervisor")
        # Stale both ways: a stamp from the future (clock mismatch) or NaN never
        # keeps a command fresh, otherwise the last command replays forever.
        if incoming is None or not abs(now_s - incoming.stamp_s) <= self.p.stale_s:
            self._last = comfort
            return GateOut(comfort, "hold", "stale")
        if incoming.hold:
            self._last = comfort
            return GateOut(comfort, "hold", "brain_hold")
        # NaN slips through np.clip and every comparison below, and would stick
        # in self._last (held steer) for good.
        if not all(map(math.isfinite, (incoming.steer, incoming.accel, v_ego, *pose_xyyaw))):
            self._last = comfort
            return GateOut(comfort, "hold", "invalid")

        cmd = incoming
        desired_accel = cmd.accel
        if supervisor_state == "DEGRADED":
            # Speed is capped; the brain's steer still passes (rate-limited
            # below), so the car keeps tracking the path on the dead-reckoned
            # pose instead of holding the last steer through a curve.
            if v_ego > self.p.v_degrade + 0.1:
                desired_accel = -self.p.a_hold
                cmd = Cmd(cmd.stamp_s, cmd.steer, desired_accel, False, cmd.seq, cmd.source)
            else:
                desired_accel = 0.0
                cmd = Cmd(cmd.stamp_s, cmd.steer, 0.0, False, cmd.seq, cmd.source)

        if lead is not None and _rss_gap(lead) < rss_dmin(lead.v_ego, lead.v_lead, self.p):
            self._last = panic
            return GateOut(panic, "hold", "rss")
        if occupancy_hit(occ_xy, pose_xyyaw, v_ego, self.p, occ_cell_m):
            self._last = panic
            return GateOut(panic, "hold", "occupancy")

        dt = max(1e-3, self.p.dt)
        d_steer = np.clip(
            cmd.steer - self._last.steer,
            -self.p.steer_rate_max * dt,
            self.p.steer_rate_max * dt,
        )
        d_acc = np.clip(
            cmd.accel - self._last.accel,
            -self.p.jerk_max * dt,
            self.p.jerk_max * dt,
        )
        out = Cmd(
            now_s,
            float(self._last.steer + d_steer),
            float(
                np.clip(
                    self._last.accel + d_acc,
                    -self.p.a_min_brake_rear,
                    self.p.a_max_accel,
                )
            ),
            False,
            cmd.seq,
            cmd.source,
        )
        # Compare the published command with the request, so the accel bound counts too.
        clipped = abs(out.steer - cmd.steer) > 1e-6 or abs(out.accel - cmd.accel) > 1e-6
        if lead is not None and _rss_gap(lead) < rss_dmin(
            max(0.0, lead.v_ego + out.accel * dt), lead.v_lead, self.p
        ):
            self._last = panic
            return GateOut(panic, "hold", "rss")
        self._last = out
        reason = "degraded" if supervisor_state == "DEGRADED" else ("clip" if clipped else "ok")
        return GateOut(out, "clip" if clipped else "pass", reason)
