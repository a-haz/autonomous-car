"""The G2 gate verdict depends only on the seed, not on match timing.

Rule, written before measuring: one G2 lap (seed 0, GNSS off after 1 s, so
NDT is the only absolute fix, with the 2 s loc_drop) is run twice, once
with the gate clock (every match 10 ms) and once with a clock that adds
U(0, 19 ms) of seeded random jitter to every match, so a match takes 10 to
29 ms, always under the 30 ms budget. Both runs must give exactly the same
EKF estimate (x, y, yaw) at every tick, the same scored result (every field
of run_gate except the informational wall-clock counts), no slow match,
and the same verdict under test_g2_gate.check.
"""
from __future__ import annotations

import numpy as np
from autocar_loc.ekf import NDT_BUDGET_MS

import test_g2_gate as g2

JITTER_S = 0.019
assert (g2.NOMINAL_MATCH_S + JITTER_S) * 1e3 < NDT_BUDGET_MS


class _RecordingLocalization(g2.Localization):
    poses: list[tuple[float, float, float]] = []

    def step(self, stamp_ns):
        pose = super().step(stamp_ns)
        _RecordingLocalization.poses.append((pose.x, pose.y, pose.theta))
        return pose


def _verdict(r: dict) -> bool:
    try:
        g2.check(r)
        return True
    except AssertionError:
        return False


def _run(monkeypatch, clock: g2.GateClock) -> tuple[dict, np.ndarray]:
    monkeypatch.setattr(g2, "Localization", _RecordingLocalization)
    _RecordingLocalization.poses = []
    seed, frac, off = g2.PARAMS[0]
    r = g2.run_gate(seed, frac, off, gnss_off=True, clock=clock)
    return r, np.array(_RecordingLocalization.poses)


def test_g2_verdict_ignores_match_time_jitter(monkeypatch):
    r_a, pose_a = _run(monkeypatch, g2.GateClock())
    jitter = g2.GateClock(jitter_s=JITTER_S, seed=12345)
    r_b, pose_b = _run(monkeypatch, jitter)
    print(f"\nnominal: {g2.row(r_a)}\njitter:  {g2.row(r_b)}\nticks={len(pose_a)} "
          f"jitter clock total {jitter.t:.3f} s over {jitter.calls // 2} matches")
    assert len(pose_a) == len(pose_b) > 0
    np.testing.assert_array_equal(pose_a, pose_b)
    info = {"wall_slow", "wall_max_ms", "states", "t"}
    assert {k: v for k, v in r_a.items() if k not in info} == {k: v for k, v in r_b.items() if k not in info}
    assert r_a["states"] == r_b["states"]
    np.testing.assert_array_equal(r_a["t"], r_b["t"])
    assert r_a["ndt_slow"] == r_b["ndt_slow"] == 0
    assert _verdict(r_a) == _verdict(r_b)
