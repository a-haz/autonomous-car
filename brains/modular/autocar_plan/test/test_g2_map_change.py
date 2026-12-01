"""G2 map-change robustness on the Python NDT stand-in.

The world the simulated lidar scans is perturbed (lidar2d.perturb_map) while
the matcher keeps the unchanged built map maps/figure8_v0/ndt_cells.csv:
- mild: 20 % of the poles moved by up to 0.3 m, 10 % removed;
- strong: 40 % moved by up to 0.6 m, 25 % removed, and 6 unmapped 1 m boxes
  3 m beside the centerline. The boxes are real obstacles: they are added
  to GT perception and to the collision check.
The perturbation draws from its own stream, seed PERTURB_SEED_BASE + seed,
separate from the lidar noise seeds (1000 + seed) and the EKF seeds.

Each run is the G2 GNSS-off lap of test_g2_gate (GNSS muted after the first
second so NDT is the only absolute fix, default fixed ndt_r, 2 s loc_drop
at 30 s), and the pass rule is test_g2_gate.check, written before
measuring: lap completed, 0 collisions, max lateral error under 0.50 m at
rear and front axle, loc alive with no HOLD, one DEGRADED episode for the
drop, RUNNING at the end. The max position error of the loc pose against
ground truth is printed, not asserted.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import pytest
from autocar_loc.gt_ins import Localization
from autocar_perc_gt.stub import CLASS_STATIC, GtObj
from autocar_plan.simple_planner import HALF_W
from autocar_vehicle_interface.lidar2d import MAP_CHANGE_LEVELS, perturb_map

import test_g2_gate as g2

PERTURB_SEED_BASE = 5000
BOX_CLEAR_M = HALF_W + 1.0  # same clearance the roadside boxes keep


class _RecordingLocalization(Localization):
    """Localization that also tracks the pose error against ground truth (scoring only)."""

    errors: list[tuple[float, float]] = []  # (t, error) of the current run

    def step(self, stamp_ns):
        pose = super().step(stamp_ns)
        x, y, _, _ = self.backend.gt()
        _RecordingLocalization.errors.append((stamp_ns * 1e-9, math.hypot(pose.x - x, pose.y - y)))
        return pose


def changed_world(level: str, seed: int):
    lane = g2._lane()
    return perturb_map(g2._LMAP, level, PERTURB_SEED_BASE + seed, lane, BOX_CLEAR_M)


@contextmanager
def map_change(level: str, seed: int):
    """Swap in the perturbed lidar world, its boxes and the error recorder for one gate run."""
    world, boxes = changed_world(level, seed)
    saved = (g2._LMAP, g2._roadside_objects, g2.Localization)
    orig_objects = g2._roadside_objects
    extra = [GtObj(200 + n, CLASS_STATIC, x, y, yaw, 1.0, 1.0, 1.0) for n, (x, y, yaw) in enumerate(boxes)]
    g2._LMAP = world
    g2._roadside_objects = lambda lane: orig_objects(lane) + extra
    g2.Localization = _RecordingLocalization
    _RecordingLocalization.errors = []
    try:
        yield world, boxes
    finally:
        g2._LMAP, g2._roadside_objects, g2.Localization = saved


def run_changed(level: str, seed: int, frac: float, off: float) -> dict:
    with map_change(level, seed) as (world, boxes):
        r = g2.run_gate(seed, frac, off, gnss_off=True)
        e = np.array(_RecordingLocalization.errors)
        r["max_pos_err"] = float(e[:, 1].max())
        # after the first second, when the EKF has left its initializing GNSS fix
        r["max_pos_err_1s"] = float(e[e[:, 0] >= 1.0, 1].max())
        r["timeline"] = _timeline(r)
    r["run"] = level
    r["n_poles"], r["n_boxes"] = len(world.poles), len(boxes)
    return r


@pytest.mark.parametrize("level", sorted(MAP_CHANGE_LEVELS))
def test_perturbation_is_seeded_and_off_the_track(level):
    lane = g2._lane()
    a, boxes_a = changed_world(level, 0)
    b, boxes_b = changed_world(level, 0)
    np.testing.assert_array_equal(a.poles, b.poles)
    assert boxes_a == boxes_b
    moved, max_move, removed, n_boxes = MAP_CHANGE_LEVELS[level]
    p0 = len(g2._LMAP.poles)
    assert len(a.poles) == p0 - int(round(removed * p0))
    assert len(boxes_a) == n_boxes
    for x, y, _ in boxes_a:
        assert np.min(np.hypot(lane[:, 0] - x, lane[:, 1] - y)) >= BOX_CLEAR_M
    # the matcher target is untouched
    assert g2._NDT is not None and g2._LMAP is not a


def _timeline(r: dict) -> str:
    out, prev = [], None
    for st, t in zip(r["states"], r["t"]):
        if st is not prev:
            out.append(f"{st.name}@{t:.2f}")
            prev = st
    return " ".join(out)


def _row(r: dict) -> str:
    return (g2.row(r) + f"  max_pos_err={r['max_pos_err']:.4f} m (after 1 s {r['max_pos_err_1s']:.4f} m)  "
            f"poles={r['n_poles']} boxes={r['n_boxes']}  timeline: {r['timeline']}")


@pytest.mark.parametrize("seed,frac,off", g2.PARAMS)
def test_g2_map_change_mild(seed, frac, off):
    r = run_changed("mild", seed, frac, off)
    print("\nG2 map change " + _row(r))
    g2.check(r)


# Marked after measuring on Dec 1, 2026. No bound, test, matcher setting or R
# was changed. All three seeds end in HOLD before the lap is done:
#   seed 0: DEGRADED at 2.44 s, HOLD at 4.72 s, rear max 0.6420 m rms 0.6348 m,
#           front max 0.9739 m rms 0.9635 m, NDT acc 1903 rej 29 nc 48,
#           max position error after 1 s 0.6425 m
#   seed 1: DEGRADED at 14.86 s, HOLD at 17.86 s, NDT acc 134 rej 0 nc 1846,
#           max position error after 1 s 0.1414 m
#   seed 2: DEGRADED at 30.06 s (the loc_drop), HOLD at 33.06 s, NDT acc 1943
#           rej 0 nc 36, max position error after 1 s 0.0791 m
# 0 collisions on every seed.
@pytest.mark.xfail(strict=True, reason="strong map change: Python NDT stand-in loses the fix and the "
                   "supervisor holds before the lap ends on all three seeds (measured Dec 1, 2026)")
@pytest.mark.parametrize("seed,frac,off", g2.PARAMS)
def test_g2_map_change_strong(seed, frac, off):
    r = run_changed("strong", seed, frac, off)
    print("\nG2 map change " + _row(r))
    g2.check(r)
