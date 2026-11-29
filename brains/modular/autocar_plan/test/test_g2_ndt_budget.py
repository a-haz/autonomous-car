"""PR-06b NDT 30 ms budget, made deterministic with an injected clock.

EkfLoc times each match with its clock (wall clock by default). These
tests inject a fake clock that makes chosen matches take 50 ms, over the
NDT_BUDGET_MS = 30 ms budget. Bounds stated before measuring:

- Every match slow, clean G2 run (built map, fixed R): every match is
  counted in n_ndt_slow, none is accepted, and the EKF output is identical,
  estimate by estimate, to the same run with NDT off (the skipped result is
  never applied, late or otherwise). The car stays RUNNING on GNSS.
- A burst of slow matches during a GNSS-only outage behaves as the loc
  health watchdog (autocar_loc.pose, thresholds unchanged) says. With
  t_last the last accepted NDT fix before the burst, loc goes unhealthy
  when the fix is older than T_ABS_STALE_S = 0.5 s, the supervisor goes
  DEGRADED after UNHEALTHY_HOLD_S = 1.0 s of that, and the dwell limit
  requests HOLD after T_DEGRADED_MAX_S = 3.0 s more:
  - 1.0 s burst: the fix never gets older than T_ABS_STALE_S plus
    UNHEALTHY_HOLD_S, so never DEGRADED, RUNNING throughout.
  - 3.0 s burst: DEGRADED at t_last + 1.5 s (within TOL_S), no HOLD,
    RUNNING again at the end.
  - 6.0 s burst: DEGRADED at t_last + 1.5 s, HOLD no later than
    t_last + 4.5 s (within TOL_S; the sigma escalation may come first), and
    HOLD to the end.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
from autocar_loc.ekf import NDT_BUDGET_MS, EkfLoc
from autocar_loc.pose import T_ABS_STALE_S, T_DEGRADED_MAX_S, UNHEALTHY_HOLD_S
from autocar_supervisor.sm import St

import test_g2_ndt as base
from test_g2_ndt_hessian import _BUILT

SLOW_S = 0.050
TOL_S = 0.10
T_BURST = 15.0
assert SLOW_S * 1e3 > NDT_BUDGET_MS


class SlowClock:
    """Each match takes SLOW_S while the EKF stamp is in [t0, t1), else 0."""

    def __init__(self, t0: float = -1.0, t1: float = 1e9) -> None:
        self.t0, self.t1 = t0, t1
        self.ekf: EkfLoc | None = None
        self.t = 0.0
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        if self.calls % 2 == 0:  # second call of a pair: end of the match
            now = self.ekf.stamp_ns * 1e-9
            if self.t0 - 1e-9 <= now < self.t1 - 1e-9:
                self.t += SLOW_S
        return self.t


def _ekf_factory(clock: SlowClock):
    def make(gt, **kw):
        if kw.get("ndt") is not None:
            kw["clock"] = clock
        ekf = EkfLoc(gt, **kw)
        if kw.get("ndt") is not None:
            clock.ekf = ekf
        return ekf
    return make


def test_g2_every_match_slow_is_skipped_never_applied(monkeypatch):
    frac, off = base.SEEDS[0]
    monkeypatch.setattr(base, "_NDT", _BUILT)
    plain = base._run(frac, off, 0, base.T_CLEAN, ndt_on=False)
    clock = SlowClock()
    monkeypatch.setattr(base, "EkfLoc", _ekf_factory(clock))
    slow = base._run(frac, off, 0, base.T_CLEAN)
    ekf = slow["ekf"]
    n_scans = len(slow["meas"])
    print(f"\nall slow: scans={n_scans} slow={ekf.n_ndt_slow} accepted={ekf.n_ndt_accepted} "
          f"rejected={ekf.n_ndt_rejected} not_converged={ekf.n_ndt_not_converged} last_ms={ekf.last_ndt_ms}  "
          f"max |pos_err diff| vs NDT off={np.abs(slow['pos_err'] - plain['pos_err']).max():.3g} m  "
          f"timeline: {base._timeline(slow)}")
    assert n_scans > 0 and ekf.n_ndt_slow == n_scans
    assert ekf.n_ndt_accepted == ekf.n_ndt_rejected == ekf.n_ndt_not_converged == 0
    np.testing.assert_array_equal(slow["pos_err"], plain["pos_err"])
    np.testing.assert_array_equal(slow["fnees"], plain["fnees"])
    assert {s for s, ti in zip(slow["state"], slow["t"]) if ti >= 1.0} == {St.RUNNING}


def _burst(monkeypatch, burst_s: float) -> tuple[dict, float]:
    monkeypatch.setattr(base, "_NDT", _BUILT)
    clock = SlowClock(T_BURST, T_BURST + burst_s)
    monkeypatch.setattr(base, "EkfLoc", _ekf_factory(clock))
    frac, off = base.SEEDS[0]
    r = base._run(frac, off, 0, base.T_END_OUT, outage=(base.T_OUT, base.OUTAGE_S))
    t = r["t"]
    before = np.where(t < T_BURST - 1e-9)[0]
    i_last = before[np.where(np.diff(r["nacc"][before], prepend=r["nacc"][before][0]) > 0)[0][-1]]
    return r, float(t[i_last])


def _first(r, state):
    idx = [i for i, s in enumerate(r["state"]) if s is state and r["t"][i] >= T_BURST - 1e-9]
    return None if not idx else float(r["t"][idx[0]])


@pytest.mark.parametrize("burst_s", [1.0, 3.0, 6.0])
def test_g2_slow_burst_follows_loc_watchdog(monkeypatch, burst_s):
    r, t_last = _burst(monkeypatch, burst_s)
    t = r["t"]
    t_deg, t_hold = _first(r, St.DEGRADED), _first(r, St.HOLD)
    slow_in = base._delta(r, "nslow", T_BURST, T_BURST + burst_s)
    acc_in = base._delta(r, "nacc", T_BURST, T_BURST + burst_s)
    deg_at = t_last + T_ABS_STALE_S + UNHEALTHY_HOLD_S
    print(f"\nslow burst {burst_s:.0f} s at {T_BURST:.0f} s: slow={slow_in} accepted_in_burst={acc_in} "
          f"t_last={t_last:.2f}  expected DEGRADED at {deg_at:.2f}  timeline: {base._timeline(r)}")
    assert acc_in == 0 and slow_in == int(round(burst_s * 10.0))
    if burst_s <= 1.0:
        assert t_deg is None and t_hold is None
        assert {s for s, ti in zip(r["state"], t) if ti >= 1.0} == {St.RUNNING}
    elif burst_s <= 3.0:
        assert t_deg == pytest.approx(deg_at, abs=TOL_S)
        assert t_hold is None and not r["hold_req"].any()
        assert r["state"][-1] is St.RUNNING
    else:
        assert t_deg == pytest.approx(deg_at, abs=TOL_S)
        assert t_hold is not None and t_deg <= t_hold <= deg_at + T_DEGRADED_MAX_S + TOL_S
        assert all(s is St.HOLD for s, ti in zip(r["state"], t) if ti >= t_hold - 1e-9)
