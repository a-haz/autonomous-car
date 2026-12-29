"""Simulated GNSS producer core (gnss_sim.SimGnss). No ROS.

Bounds, written before measuring:
- Noise off, the round trip through the conversion loc_node uses is under
  ROUND_TRIP_BAR_M = 0.01 m on every centerline point and on the corners of the
  figure-8 bounding box.
- Noise on, over N_SAMPLES = 20000 fixes the sample sigma of each axis is
  within SIGMA_TOL = 3 % of the configured one. The standard error of a sample
  sigma is 1 / sqrt(2 N) = 0.5 %, so this is 6 standard errors. The mean is
  within MEAN_BAR_M = 0.01 m, 4.7 standard errors of 0.30 / sqrt(N).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from autocar_bringup.launch_contract import DEFAULT_MAP, MapOrigin, load_map_origin
from autocar_loc.ekf import GNSS_RATE_HZ, SIGMA_GNSS_M
from autocar_loc.geodesy import gnss_to_xy
from autocar_vehicle_interface.gnss_sim import SIGMA_V_M, JumpWindow, SimGnss, TimeWindow

CENTERLINE = Path(__file__).resolve().parents[3] / "maps" / "figure8_v0" / "centerline.csv"
ORIGIN = load_map_origin(DEFAULT_MAP)
MS = 1_000_000
ROUND_TRIP_BAR_M = 0.01
N_SAMPLES = 20_000
SIGMA_TOL = 0.03
MEAN_BAR_M = 0.01


def _to_xy(fix, origin=ORIGIN) -> tuple[float, float]:
    return gnss_to_xy(fix.lat_deg, fix.lon_deg, origin.lat_deg, origin.lon_deg)


def _fixes(gnss: SimGnss, t_end_s: float, dt_ms: int = 20, t0_ms: int = 0, x: float = 3.0, y: float = -4.0) -> list:
    out = [gnss.step(ms * MS, x, y) for ms in range(t0_ms, t0_ms + round(t_end_s * 1e3), dt_ms)]
    return [f for f in out if f is not None]


def test_defaults_match_the_ekf_measurement_model() -> None:
    g = SimGnss(ORIGIN)
    assert g.sigma_h_m == SIGMA_GNSS_M == 0.30
    assert g.rate_hz == GNSS_RATE_HZ == 10.0


def test_noise_off_round_trip_under_1cm_over_figure8() -> None:
    with CENTERLINE.open(encoding="utf-8") as f:
        pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
    assert len(pts) > 100
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pts += [(x, y) for x in (min(xs), max(xs)) for y in (min(ys), max(ys))]
    # A non-zero altitude shows that the origin altitude reaches the fix.
    origin = MapOrigin(ORIGIN.lat_deg, ORIGIN.lon_deg, 12.5)
    g = SimGnss(origin, sigma_h_m=0.0, sigma_v_m=0.0)
    worst = 0.0
    for i, (x, y) in enumerate(pts):
        fix = g.step(i * 100 * MS, x, y)
        assert fix is not None and fix.alt_m == 12.5 and fix.cov == (0.0,) * 9
        xr, yr = _to_xy(fix, origin)
        worst = max(worst, math.hypot(xr - x, yr - y))
    print(f"GNSS round trip points={len(pts)} max_err={worst:.3e} m")
    assert worst < ROUND_TRIP_BAR_M


def test_noise_sigma_mean_and_covariance() -> None:
    g = SimGnss(ORIGIN, seed=0)
    x, y = 10.0, -7.0
    fixes = [g.step(i * 100 * MS, x, y) for i in range(N_SAMPLES)]
    e = np.array([(*_to_xy(f), f.alt_m) for f in fixes]) - (x, y, ORIGIN.alt_m)
    sigma, mean = e.std(axis=0, ddof=1), e.mean(axis=0)
    print(f"GNSS noise n={N_SAMPLES} sigma_x={sigma[0]:.4f} sigma_y={sigma[1]:.4f} sigma_alt={sigma[2]:.4f} "
          f"mean_x={mean[0]:+.4f} mean_y={mean[1]:+.4f} mean_alt={mean[2]:+.4f} m")
    assert sigma[:2] == pytest.approx([SIGMA_GNSS_M] * 2, rel=SIGMA_TOL)
    assert sigma[2] == pytest.approx(SIGMA_V_M, rel=SIGMA_TOL)
    assert np.all(np.abs(mean[:2]) < MEAN_BAR_M)
    # The reported covariance is the noise added: ENU, row-major, diagonal.
    assert np.array(fixes[0].cov).reshape(3, 3) == pytest.approx(
        np.diag([SIGMA_GNSS_M**2, SIGMA_GNSS_M**2, SIGMA_V_M**2]))


def test_same_seed_same_output_and_reset_replays_it() -> None:
    a, b, other = SimGnss(ORIGIN, seed=3), SimGnss(ORIGIN, seed=3), SimGnss(ORIGIN, seed=4)
    first = _fixes(a, 5.0)
    assert first == _fixes(b, 5.0)
    assert first != _fixes(other, 5.0)
    a.reset()
    assert _fixes(a, 5.0) == first
    # Stamps going back to zero are a sim restart, no explicit reset needed.
    assert _fixes(a, 5.0) == first


@pytest.mark.parametrize("rate_hz,dt_ms,expected", [(10.0, 20, 100), (5.0, 20, 50), (10.0, 30, 100)])
def test_rate_holds_for_any_faster_pose_input(rate_hz: float, dt_ms: int, expected: int) -> None:
    # Exact count over 10 s, also when the pose period does not divide the fix period.
    assert len(_fixes(SimGnss(ORIGIN, rate_hz=rate_hz), 10.0, dt_ms=dt_ms)) == expected


def test_grid_starts_at_the_first_pose() -> None:
    stamps = [f.stamp_ns // MS for f in _fixes(SimGnss(ORIGIN), 0.5, t0_ms=7010)]
    assert stamps == [7010, 7110, 7210, 7310, 7410]


def test_dropout_window_produces_no_fixes_and_keeps_the_noise_stream() -> None:
    clean = _fixes(SimGnss(ORIGIN, seed=1), 6.0)
    dropped = _fixes(SimGnss(ORIGIN, seed=1, dropouts=[TimeWindow(2.0, 1.5), TimeWindow(5.0, 0.3)]), 6.0)

    def muted(f) -> bool:
        return 2000 <= f.stamp_ns // MS < 3500 or 5000 <= f.stamp_ns // MS < 5300

    assert sum(muted(f) for f in clean) == 15 + 3
    assert not any(muted(f) for f in dropped)
    assert dropped == [f for f in clean if not muted(f)]


def test_jump_window_offsets_fixes_and_keeps_the_covariance() -> None:
    clean = _fixes(SimGnss(ORIGIN, seed=1), 4.0)
    jumped = _fixes(SimGnss(ORIGIN, seed=1, jumps=[JumpWindow(1.0, 2.0, 3.0, -4.0)]), 4.0)
    assert len(clean) == len(jumped)
    for a, b in zip(clean, jumped):
        inside = 1000 <= a.stamp_ns // MS < 3000
        dx, dy = np.subtract(_to_xy(b), _to_xy(a))
        assert (dx, dy) == pytest.approx((3.0, -4.0) if inside else (0.0, 0.0), abs=1e-6)
        assert a.cov == b.cov


@pytest.mark.parametrize("kwargs", [
    {"origin": MapOrigin(float("nan"), float("nan"))},
    {"origin": MapOrigin(90.0, 0.0)},
    {"origin": MapOrigin(0.0, 180.5)},
    {"sigma_h_m": -0.1},
    {"sigma_v_m": float("nan")},
    {"rate_hz": 0.0},
])
def test_bad_configuration_is_refused(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SimGnss(**{"origin": ORIGIN, **kwargs})


def test_bad_windows_and_poses_are_refused() -> None:
    for start_s, duration_s in ((float("nan"), 1.0), (0.0, 0.0), (0.0, -1.0), (0.0, float("inf"))):
        with pytest.raises(ValueError):
            TimeWindow(start_s, duration_s)
    with pytest.raises(ValueError):
        JumpWindow(0.0, 1.0, float("nan"), 0.0)
    with pytest.raises(ValueError):
        SimGnss(ORIGIN).step(0, float("nan"), 0.0)
