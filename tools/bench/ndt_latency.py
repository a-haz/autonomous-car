"""Local NDT latency benchmark (PR-06b). Prints a table; not run in CI.

Budget rule, written before measuring: on the machine that runs this, the
99th percentile of Ndt2D match latency must be under 30 ms (the design
budget for lidar matching) for every R path. The process exits non-zero
otherwise.

Setup: the built figure-8 cell map (maps/figure8_v0/ndt_cells.csv) as the
target, one open-loop lap per seed in the bicycle twin (5 m/s, steering fed
forward from the centerline curvature, the drive of build_ndt_map.py), the
seeded 2D lidar on lidar seeds 1000, 1001 and 1002 (not the map build seed
7), and EkfLoc with GNSS and NDT on at 10 Hz. Every match is timed with the
EKF's injected clock (wall clock). The three R paths (fixed, hessian,
hessian_deg) share the matcher; they differ in the R the EKF applies, so in
the prior used as the initial guess.

This is the Python v0 stand-in, not the ndt_omp pin.
"""
from __future__ import annotations

import math
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("brains/modular/autocar_ctrl", "brains/modular/autocar_loc",
            "vehicle_interface/autocar_vehicle_interface", "tools/maps"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import numpy as np  # noqa: E402
from autocar_ctrl.bicycle import BicycleParams, BicycleState  # noqa: E402
from autocar_loc.ekf import EkfLoc  # noqa: E402
from autocar_loc.ndt2d import Ndt2D  # noqa: E402
from autocar_vehicle_interface.bicycle import BicycleBackend  # noqa: E402
from autocar_vehicle_interface.lidar2d import LandmarkMap, SimLidar2D  # noqa: E402

from make_figure8 import load_centerline  # noqa: E402

BUDGET_MS = 30.0
SEEDS = (1000, 1001, 1002)
MODES = ("fixed", "hessian", "hessian_deg")
MAP_DIR = ROOT / "maps" / "figure8_v0"
DT = 0.02
V_LAP = 5.0


class TimingClock:
    """Wall clock that also records each match duration (pairs of calls)."""

    def __init__(self) -> None:
        self.t0: float | None = None
        self.ms: list[float] = []

    def __call__(self) -> float:
        t = time.perf_counter()
        if self.t0 is None:
            self.t0 = t
        else:
            self.ms.append((t - self.t0) * 1e3)
            self.t0 = None
        return t


def lap_latencies(ndt: Ndt2D, seed: int, mode: str) -> list[float]:
    cl = np.array(load_centerline(MAP_DIR / "centerline.csv"))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cl[:, 0]), np.diff(cl[:, 1])))])
    p = BicycleParams()
    be = BicycleBackend(BicycleState(cl[0, 0], cl[0, 1], cl[0, 2], V_LAP), p)
    be.attach_lidar(SimLidar2D(LandmarkMap.from_csv(MAP_DIR / "landmarks.csv"), seed=seed))
    clock = TimingClock()

    def gt():
        st = be.state
        return (st.x, st.y, st.yaw, st.v)

    ekf = EkfLoc(gt, seed=seed, ndt=ndt, scan=lambda: be.lidar.points(be.lidar_scan()), ndt_r=mode, clock=clock)
    dist, k = 0.0, 0
    while dist < s[-1]:
        ekf.estimate(int(round(k * DT * 1e9)))
        be.set_command(math.atan(p.L * float(np.interp(dist, s, cl[:, 3]))), 0.0)
        before = be.state
        be.step(DT)
        dist += math.hypot(be.state.x - before.x, be.state.y - before.y)
        k += 1
    return clock.ms


def cpu_name() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        model = next(line.split(":", 1)[1].strip() for line in out.splitlines() if line.startswith("Model name"))
        n = next(line.split(":", 1)[1].strip() for line in out.splitlines() if line.startswith("CPU(s)"))
        return f"{model}, {n} CPUs"
    except Exception:
        return platform.processor() or platform.machine()


def main() -> int:
    ndt = Ndt2D.from_cell_map(MAP_DIR / "ndt_cells.csv")
    print(f"CPU: {cpu_name()}  python {platform.python_version()}  numpy {np.__version__}")
    print(f"{'R path':<12} {'seed':>5} {'matches':>8} {'p50':>7} {'p95':>7} {'p99':>7} {'max':>7}  (ms)")
    ok = True
    for mode in MODES:
        allms = []
        for seed in SEEDS:
            ms = np.array(lap_latencies(ndt, seed, mode))
            allms.append(ms)
            q = np.percentile(ms, [50, 95, 99])
            print(f"{mode:<12} {seed:>5} {len(ms):>8} {q[0]:7.2f} {q[1]:7.2f} {q[2]:7.2f} {ms.max():7.2f}")
        a = np.concatenate(allms)
        q = np.percentile(a, [50, 95, 99])
        ok &= bool(q[2] < BUDGET_MS)
        print(f"{mode:<12} {'all':>5} {len(a):>8} {q[0]:7.2f} {q[1]:7.2f} {q[2]:7.2f} {a.max():7.2f}  "
              f"p99 < {BUDGET_MS:.0f} ms: {'yes' if q[2] < BUDGET_MS else 'NO'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
