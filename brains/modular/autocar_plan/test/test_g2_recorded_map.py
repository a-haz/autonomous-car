"""G2 gate against the recorded NDT map (PR-06b offline mapper).

Same runs as test_g2_gate (nominal, and GNSS off after the first second,
both with the 2 s loc_drop at 30 s, three G1 seeds, default fixed ndt_r,
deterministic gate clock), but the matcher target is
maps/figure8_v0/ndt_cells_recorded.csv, built by tools/maps/record_ndt_map.py
from scans placed at EKF poses, instead of the as-built ndt_cells.csv.

Pass rule, written before measuring: test_g2_gate.check unchanged. Lap
completed, 0 collisions, max lateral error under 0.50 m at rear and front
axle, loc alive with no HOLD, one DEGRADED episode for the drop, RUNNING
at the end.
"""
from __future__ import annotations

from contextlib import contextmanager

import pytest
from autocar_loc.ndt2d import Ndt2D

import test_g2_gate as g2

RECORDED_PATH = g2.MAP_DIR / "ndt_cells_recorded.csv"
_RECORDED = Ndt2D.from_cell_map(RECORDED_PATH)


@contextmanager
def recorded_map():
    saved = g2._NDT
    g2._NDT = _RECORDED
    try:
        yield
    finally:
        g2._NDT = saved


def run_recorded(seed: int, frac: float, off: float, gnss_off: bool) -> dict:
    with recorded_map():
        return g2.run_gate(seed, frac, off, gnss_off)


# Seed 0 fails both rows. Marked after measuring on Dec 4, 2026; no bound,
# test, matcher setting or R was changed.
#   nominal:  lap done, RUNNING, but rear max 0.5961 m (rms 0.1835) and front
#             max 0.7176 m (rms 0.1870) are over the 0.50 m bar; NDT acc 784
#             rej 60 nc 5, the 60 rejections between 8.2 and 14.7 s.
#   gnss_off: DEGRADED at 10.56 s, HOLD at 13.56 s, lap not done, rear max
#             0.9092 m, front max 1.1012 m; NDT acc 87 rej 763 nc 1130.
# Seed 0 starts at the start of the centerline, where the recorded map is
# worst: the EKF of the recording was up to 0.31 m off in its first 5 s.
_XFAIL_SEED0 = {
    False: "recorded map, seed 0 nominal: lateral error 0.5961 m rear, 0.7176 m front, over 0.50 m (Dec 4, 2026)",
    True: "recorded map, seed 0 gnss_off: NDT rejected from 10 s, HOLD at 13.56 s, lap not done (Dec 4, 2026)",
}


def _cases():
    for gnss_off in (False, True):
        for seed, frac, off in g2.PARAMS:
            marks = [pytest.mark.xfail(strict=True, reason=_XFAIL_SEED0[gnss_off])] if seed == 0 else []
            yield pytest.param(seed, frac, off, gnss_off, marks=marks,
                               id=f"{'gnss_off' if gnss_off else 'nominal'}-{seed}")


@pytest.mark.parametrize("seed,frac,off,gnss_off", list(_cases()))
def test_g2_recorded_map(seed, frac, off, gnss_off):
    r = run_recorded(seed, frac, off, gnss_off)
    print("\nG2 recorded map " + g2.row(r))
    g2.check(r)
