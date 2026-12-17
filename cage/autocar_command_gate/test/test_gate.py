"""PR-02 gate tests. No ROS."""
from __future__ import annotations

import math

import numpy as np

from autocar_command_gate.gate import (
    Cmd,
    CommandGate,
    GateParams,
    Lead,
    occupancy_hit,
    rss_dmin,
    select_lead,
    slice_to_xy,
)


def _healthy_cmd(now: float, steer: float = 0.0, accel: float = 1.0) -> Cmd:
    return Cmd(now, steer, accel, False, 1, "A")


def test_rss_uses_two_decelerations() -> None:
    p = GateParams(a_min_brake_rear=6.0, a_max_brake_front=8.0)
    two = rss_dmin(10.0, 10.0, p)
    same = rss_dmin(10.0, 10.0, GateParams(a_min_brake_rear=6.0, a_max_brake_front=6.0))
    assert two > same
    v_r, v_f = 10.0, 10.0
    rho, a_max_a = p.rho_s, p.a_max_accel
    expect = v_r * rho + 0.5 * a_max_a * rho * rho
    expect += (v_r + rho * a_max_a) ** 2 / (2.0 * 6.0)
    expect -= (v_f * v_f) / (2.0 * 8.0)
    assert abs(two - expect) < 1e-9


def test_degraded_one_tick_command_shape() -> None:
    p = GateParams()
    g = CommandGate(p)
    g._last = Cmd(0.0, 0.12, 0.0, False, 0, "gate")
    now = 1.0
    incoming = _healthy_cmd(now, steer=0.4, accel=2.0)
    out = g.tick(now, incoming, "DEGRADED", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 11.0, False)
    assert out.reason == "degraded"
    assert out.verdict == "clip"
    assert abs(out.cmd.steer - (0.12 + p.steer_rate_max * p.dt)) < 1e-9  # brain steer, rate-limited
    j = p.jerk_max * p.dt
    assert abs(out.cmd.accel + j) < 1e-6
    assert out.cmd.accel != -p.a_hold


def test_degraded_settle_after_117_or_3s() -> None:
    p = GateParams()
    g = CommandGate(p)
    v = 11.0
    n = 150
    for i in range(n):
        now = i * p.dt
        incoming = _healthy_cmd(now, accel=2.0)
        out = g.tick(now, incoming, "DEGRADED", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), v, False)
        v = max(0.0, v + out.cmd.accel * p.dt)
    assert v <= p.v_degrade + 1e-3


def test_rss_hold_then_clip_recheck() -> None:
    p = GateParams()
    g = CommandGate(p)
    dmin = rss_dmin(10.0, 0.0, p)
    lead = Lead(dx=dmin * 0.5, v_rel=-10.0, v_ego=10.0, v_lead=0.0)
    out = g.tick(0.0, _healthy_cmd(0.0), "RUNNING", lead, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 10.0, False)
    assert out.verdict == "hold"
    assert out.reason == "rss"
    assert abs(out.cmd.accel + p.a_min_brake_rear) < 1e-9


def test_stale_is_comfort_hold() -> None:
    g = CommandGate()
    out = g.tick(1.0, _healthy_cmd(0.0), "RUNNING", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 5.0, False)
    assert out.verdict == "hold"
    assert out.reason == "stale"
    assert abs(out.cmd.accel + g.p.a_hold) < 1e-9


def test_nan_or_future_stamp_is_stale() -> None:
    nan = float("nan")
    for now, stamp in ((100.0, nan), (10.0, 1.7e9), (500.0, 1.7e9)):
        g = CommandGate()
        out = g.tick(now, _healthy_cmd(stamp), "RUNNING", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 5.0, False)
        assert (out.verdict, out.reason) == ("hold", "stale")
    g = CommandGate()
    out = g.tick(1.0, _healthy_cmd(1.05), "RUNNING", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 5.0, False)
    assert out.verdict != "hold"


def test_nan_command_is_held_and_does_not_stick() -> None:
    nan = float("nan")
    occ = np.zeros((0, 2), np.float32)
    g = CommandGate()
    for steer, accel in ((nan, 0.5), (0.0, nan), (float("inf"), 0.5)):
        out = g.tick(0.0, _healthy_cmd(0.0, steer=steer, accel=accel), "RUNNING", None, occ, (0.0, 0.0, 0.0), 5.0, False)
        assert (out.verdict, out.reason) == ("hold", "invalid")
        assert np.isfinite([out.cmd.steer, out.cmd.accel]).all()
    out = g.tick(0.02, _healthy_cmd(0.02), "RUNNING", None, occ, (0.0, 0.0, 0.0), 5.0, False)
    assert out.verdict != "hold"
    assert np.isfinite([out.cmd.steer, out.cmd.accel]).all()


def test_non_finite_ego_state_holds() -> None:
    nan = float("nan")
    occ = np.zeros((0, 2), np.float32)
    lead = Lead(dx=1.0, v_rel=-10.0, v_ego=nan, v_lead=0.0)
    for v, pose in ((nan, (0.0, 0.0, 0.0)), (5.0, (nan, 0.0, 0.0)), (5.0, (0.0, 0.0, nan))):
        out = CommandGate().tick(0.0, _healthy_cmd(0.0), "RUNNING", lead, occ, pose, v, False)
        assert out.verdict == "hold"


def test_accel_bound_is_reported_as_clip() -> None:
    p = GateParams()
    g = CommandGate(p)
    g._last = Cmd(0.0, 0.0, p.a_max_accel, False, 0, "A")
    ask = p.a_max_accel + 0.5 * p.jerk_max * p.dt
    out = g.tick(0.0, _healthy_cmd(0.0, accel=ask), "RUNNING", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 5.0, False)
    assert abs(out.cmd.accel - p.a_max_accel) < 1e-9
    assert (out.verdict, out.reason) == ("clip", "clip")
    g = CommandGate(p)
    out = g.tick(0.0, _healthy_cmd(0.0, accel=0.05), "RUNNING", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 5.0, False)
    assert (out.verdict, out.reason) == ("pass", "ok")


def test_hold_seq_wraps_at_uint32() -> None:
    occ = np.zeros((0, 2), np.float32)
    g = CommandGate()
    g.tick(0.0, Cmd(0.0, 0.0, 0.0, False, 0xFFFFFFFF, "A"), "RUNNING", None, occ, (0.0, 0.0, 0.0), 0.0, False)
    out = g.tick(1.0, None, "RUNNING", None, occ, (0.0, 0.0, 0.0), 0.0, False)
    assert out.verdict == "hold"
    assert out.cmd.seq == 0


def test_none_brain_supervisor_is_comfort() -> None:
    g = CommandGate()
    out = g.tick(0.0, _healthy_cmd(0.0), "INIT", None, np.zeros((0, 2), np.float32), (0.0, 0.0, 0.0), 0.0, False)
    assert out.verdict == "hold"
    assert out.reason == "supervisor"


def test_occupancy_hit_epsilon_only() -> None:
    p = GateParams(inflate_m=0.05)
    occ = np.array([[0.0, 0.0]], dtype=np.float32)
    assert occupancy_hit(occ, (0.0, 0.0, 0.0), 8.0, p)


def test_occupancy_hit_anywhere_on_the_braking_path() -> None:
    p = GateParams()
    v = 10.0
    t = min(p.horizon_s, v / p.a_min_brake_rear)
    reach = v * t - 0.5 * p.a_min_brake_rear * t * t
    for x in np.arange(0.0, reach, 0.01):
        assert occupancy_hit(np.array([[x, 0.0]], np.float32), (0.0, 0.0, 0.0), v, p), x
    for xy in ((reach + 0.2, 0.0), (-0.2, 0.0), (3.0, 0.2)):
        assert not occupancy_hit(np.array([xy], np.float32), (0.0, 0.0, 0.0), v, p), xy


def test_occupancy_hit_path_along_cell_edge() -> None:
    p = GateParams()
    xs, ys = np.meshgrid(np.arange(4.05, 6.0, 0.1), (-0.15, -0.05, 0.05, 0.15))
    occ = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    assert occupancy_hit(occ, (0.0, 0.0, 0.0), 11.0, p, cell_m=0.1)
    out = CommandGate(p).tick(
        0.0, _healthy_cmd(0.0), "RUNNING", None, occ, (0.0, 0.0, 0.0), 11.0, False, occ_cell_m=0.1
    )
    assert (out.verdict, out.reason) == ("hold", "occupancy")


def test_select_lead_ignores_static() -> None:
    p = GateParams()
    lead = select_lead([(6, 8.0, 0.0), (1, 12.0, 0.0)], (0.0, 0.0, 0.0), 8.0, p, [0.0, 0.0])
    assert lead is not None
    assert abs(lead.dx - 12.0) < 1e-6


def test_slice_to_xy_centroids() -> None:
    class S:
        width = 4
        height = 3
        resolution = 1.0
        origin_x = 0.0
        origin_y = 0.0
        cells = [0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0]

    xy = slice_to_xy(S())
    assert xy.shape == (1, 2)
    assert abs(xy[0, 0] - 1.5) < 1e-5
    assert abs(xy[0, 1] - 1.5) < 1e-5


def test_rss_gap_is_bumper_to_bumper() -> None:
    from autocar_command_gate.gate import bumper_gap
    p = GateParams()
    assert p.ego_front_m == 2.70  # base_link to front bumper: the L x track chassis rectangle
    # 4.5 m actor centred 10 m ahead of base_link: 10 - 2.70 - 4.5 / 2 = 5.05 m by hand.
    assert abs(bumper_gap(10.0, 4.5, p) - 5.05) < 1e-12
    # Footprints just touching: ego front bumper on the actor's rear edge.
    assert bumper_gap(p.ego_front_m + 0.5 * 4.5, 4.5, p) == 0.0
    lead = select_lead([(1, 10.0, 0.0)], (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5])
    assert lead is not None and abs(lead.dx - 10.0) < 1e-12 and abs(lead.gap - 5.05) < 1e-12


def test_rss_holds_on_bumper_gap_not_center_distance() -> None:
    from autocar_command_gate.gate import Lead, bumper_gap
    p = GateParams()
    gate = CommandGate(p)
    dmin = rss_dmin(5.0, 3.0, p)
    dx = dmin + p.ego_front_m  # center distance clears RSS, the bumper gap (4.5 m lead) does not
    lead = Lead(dx=dx, v_rel=-2.0, v_ego=5.0, v_lead=3.0, gap=bumper_gap(dx, 4.5, p))
    out = gate.tick(0.0, _healthy_cmd(0.0, accel=0.0), "RUNNING", lead, np.zeros((0, 2), np.float32),
                    (0.0, 0.0, 0.0), 5.0, False)
    assert out.verdict == "hold" and out.reason == "rss"


def test_footprint_in_corridor_hand_cases() -> None:
    from autocar_command_gate.gate import footprint_in_corridor
    p = GateParams()
    half = 0.5 * p.track_m + p.r_inflate  # 0.5 * 1.55 + 0.30 = 1.075 m
    assert abs(half - 1.075) < 1e-12
    L, W = 4.5, 1.8
    # Aligned, center 1.5 m to the side (outside 1.075), near side at 1.5 - 0.9 = 0.6 m: inside.
    assert footprint_in_corridor(1.5, 0.0, L, W, p)
    assert not footprint_in_corridor(1.5, 0.0, 0.0, 0.0, p)  # its center alone is outside
    # Rotated 5 deg nose away, center at 2.11767 m: across-heading reach is
    # 2.25 sin 5 + 0.9 cos 5 = 0.19610 + 0.89657 = 1.09267 m, so the near (rear) corner
    # sits at 1.02500 m, inside; the front near corner at 2.11767 - 0.89657 + 0.19610
    # = 1.41720 m and the whole near side unrotated (2.11767 - 0.9 = 1.21767 m) are outside.
    dy = 2.11767
    assert footprint_in_corridor(dy, math.radians(5.0), L, W, p)
    assert footprint_in_corridor(-dy, math.radians(-5.0), L, W, p)  # mirror image on the right
    assert not footprint_in_corridor(dy, 0.0, L, W, p)
    # Fully in the next lane (3.5 m over), near side at 3.5 - 0.9 = 2.6 m: not inside.
    assert not footprint_in_corridor(3.5, 0.0, L, W, p)
    assert not footprint_in_corridor(-3.5, 0.0, L, W, p)


def test_select_lead_takes_footprint_not_center() -> None:
    p = GateParams()
    objs = [(1, 10.0, 1.5)]  # 4.5 x 1.8 car, center 1.5 m to the left, aligned
    assert select_lead(objs, (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5]) is None  # no width: center test
    lead = select_lead(objs, (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5], [1.8], [0.0])
    assert lead is not None and abs(lead.gap - 5.05) < 1e-12
    assert select_lead([(1, 10.0, 3.5)], (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5], [1.8], [0.0]) is None


def _arc_right(R: float, length: float, step: float) -> np.ndarray:
    """Clockwise arc from the origin heading +x, center (0, -R), sampled every step metres."""
    s = np.arange(0.0, length + 1e-9, step)
    return np.stack([R * np.sin(s / R), -R * (1.0 - np.cos(s / R))], axis=1)


def test_path_lateral_hand_cases() -> None:
    from autocar_command_gate.gate import path_lateral
    straight = np.array([[0.0, 0.0], [20.0, 0.0]])
    lat, yaw = path_lateral(straight, 10.0, 1.5)
    assert abs(lat - 1.5) < 1e-12 and yaw == 0.0
    assert abs(path_lateral(straight, 10.0, -1.5)[0] + 1.5) < 1e-12
    assert abs(path_lateral(straight, 25.0, 2.0)[0] - 2.0) < 1e-12  # past the end: last segment extended
    # Figure-8 arc, R = 34.1 m, turning right. 12 m along it: theta = 12 / 34.1 = 0.351906 rad,
    # cos = 0.938717, sin = 0.344690; path point (11.7539, -2.0898), left normal (0.344690, 0.938717).
    R, s, off = 34.1, 12.0, 3.5
    th = s / R
    px, py = R * math.sin(th), -R * (1.0 - math.cos(th))
    ox, oy = px + off * math.sin(th), py + off * math.cos(th)  # 3.5 m left of the path: the next lane
    lat, yaw = path_lateral(_arc_right(R, 30.0, 0.25), ox, oy)
    assert abs(lat - 3.5) < 1e-3 and abs(yaw + th) < 0.25 / R  # chord sag 0.25^2 / (8 R) = 0.0002 m


def test_path_corridor_rejects_next_lane_on_a_curve() -> None:
    from autocar_command_gate.gate import footprint_in_corridor
    p = GateParams()
    R, s, off = 34.1, 12.0, 3.5
    th = s / R
    ox = R * math.sin(th) + off * math.sin(th)
    oy = -R * (1.0 - math.cos(th)) + off * math.cos(th)
    # In the straight strip along ego heading the next-lane car sits at dy = -2.0898 + 3.2855
    # = 1.1957 m, yawed -20.16 deg; its reach 2.25 sin + 0.9 cos = 0.7756 + 0.8448 = 1.6204 m
    # crosses the 1.075 m bound, so the strip takes it as a lead (the Dec 16 false lead).
    assert abs(oy - 1.1957) < 1e-3
    assert footprint_in_corridor(oy, -th, 4.5, 1.8, p)
    assert select_lead([(1, ox, oy)], (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5], [1.8], [-th]) is not None
    # Following the path it is 3.5 m over and aligned: near side 2.6 m, not a lead.
    path = _arc_right(R, 30.0, 0.25)
    assert select_lead([(1, ox, oy)], (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5], [1.8], [-th], path) is None
    # A car straddling the path 1.5 m left of it, aligned with it, is still a lead.
    ix, iy = R * math.sin(th) + 1.5 * math.sin(th), -R * (1.0 - math.cos(th)) + 1.5 * math.cos(th)
    assert select_lead([(1, ix, iy)], (0.0, 0.0, 0.0), 8.0, p, [3.0], [4.5], [1.8], [-th], path) is not None
