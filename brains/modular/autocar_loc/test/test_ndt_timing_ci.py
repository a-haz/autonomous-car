"""CI timing check for the Python v0 NDT matcher on the built map.

Loose bound, written before measuring: over the 60 matches of the
figure-8 pose set (3 seeds x 20 poses, 0.5 m / 5 deg guesses), the 99th
percentile match time is under CI_P99_BAR_MS = 150 ms, five times the
30 ms design budget, so a slow shared CI runner does not fail it. The
strict p99 < 30 ms rule is the local benchmark tools/bench/ndt_latency.py.
"""
from __future__ import annotations

import time

import numpy as np
from autocar_loc.ndt2d import Ndt2D
from autocar_vehicle_interface.lidar2d import LandmarkMap, SimLidar2D

import make_figure8
from test_ndt2d import GUESS_POS_M, GUESS_YAW_DEG, MAP_DIR, N_POSES, SEEDS, _guess, _poses

CI_P99_BAR_MS = 150.0


def test_ndt_match_time_ci_loose():
    lmap = LandmarkMap.from_csv(MAP_DIR / "landmarks.csv")
    ndt = Ndt2D.from_cell_map(MAP_DIR / "ndt_cells.csv")
    cl = np.array(make_figure8.load_centerline(MAP_DIR / "centerline.csv"))
    ms = []
    for seed in SEEDS:
        rng, poses = _poses(seed, cl, N_POSES)
        lidar = SimLidar2D(lmap, seed=seed)
        for x, y, yaw in poses:
            pts = lidar.points(lidar.scan(x, y, yaw))
            g = _guess(rng, x, y, yaw, GUESS_POS_M, GUESS_YAW_DEG)
            t0 = time.perf_counter()
            ndt.align(pts, g)
            ms.append((time.perf_counter() - t0) * 1e3)
    ms = np.array(ms)
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    print(f"\nNDT match time on this runner: n={len(ms)} p50={p50:.2f} p95={p95:.2f} p99={p99:.2f} "
          f"max={ms.max():.2f} ms (CI bar p99 < {CI_P99_BAR_MS:.0f} ms, design budget 30 ms)")
    assert p99 < CI_P99_BAR_MS
