"""Offline NDT mapper on the Python stand-in (PR-06b).

Builds an NDT cell map from a recorded drive placed at estimated poses,
not at ground truth. One open-loop figure-8 lap on the bicycle twin with
the canned G0 command (test_g0_open_loop: steering from the centerline
curvature at the planned distance v t, no acceleration, no pose feedback,
no brain), starting at the start of the centerline at V_CRUISE. While it
drives:

- EkfLoc runs with GNSS on and NDT off (IMU, wheel odometry and 10 Hz
  GNSS, EKF seed RECORD_SEED). Ground truth only feeds those simulated
  sensors, as in every other test.
- Every 1 / SCAN_HZ the seeded SimLidar2D (lidar seed RECORD_SEED) scans
  maps/figure8_v0/landmarks.csv, and the returns are put in the map frame
  with the EKF estimate of that tick.

The stacked cloud is voxelized and cut into cells exactly as
build_ndt_map.py does (VOXEL_M, CELL_SIZES_M, MIN_CELL_VOXELS) and written
to maps/figure8_v0/ndt_cells_recorded.csv in the same format as
ndt_cells.csv, which Ndt2D.from_cell_map reads. ndt_cells.csv, the
as-built map placed at ground-truth poses, is not touched. The build is
deterministic for a fixed RECORD_SEED.

Map error against the as-built map, fixed before measuring, on the 1.0 m
cells (the fine pass):
- centroid offset: for every recorded cell whose index is also in the
  as-built map, the distance between the two cell means; reported as
  median, 95th percentile and max, in m,
- matched-cell fraction: the share of recorded cells whose index is in the
  as-built map, and the share of as-built cells whose index is in the
  recorded map.
The pose error of the recording (EKF estimate at each scan against ground
truth, RMS and max) is printed as well.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("brains/modular/autocar_ctrl", "brains/modular/autocar_loc", "cage/autocar_command_gate",
            "cage/autocar_mcu_bridge", "cage/autocar_supervisor", "vehicle_interface/autocar_vehicle_interface",
            "vehicle_interface/autocar_vehicle_interface/test", "tools/maps"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import numpy as np  # noqa: E402
from autocar_ctrl.bicycle import BicycleState  # noqa: E402
from autocar_loc.ekf import EkfLoc  # noqa: E402
from autocar_vehicle_interface.bicycle import BicycleBackend  # noqa: E402
from autocar_vehicle_interface.lidar2d import LandmarkMap, SimLidar2D  # noqa: E402

import build_ndt_map as asbuilt  # noqa: E402
from make_figure8 import load_centerline  # noqa: E402
from test_g0_open_loop import DT, PLANT_P, V_CRUISE, _canned_commands, _s_of  # noqa: E402

RECORD_SEED = 7
SCAN_HZ = asbuilt.SCAN_HZ
MAP_DIR = asbuilt.MAP_DIR
OUT_PATH = MAP_DIR / "ndt_cells_recorded.csv"
ASBUILT_PATH = asbuilt.OUT_PATH
METRIC_CELL_M = 1.0


def record_lap(seed: int = RECORD_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Stacked returns in map frame placed at the EKF pose, (N, 2), and the
    EKF position error at each scan, (M,)."""
    pts = load_centerline(MAP_DIR / "centerline.csv")
    n_steps = int(_s_of(pts)[-1] / V_CRUISE / DT) + 1
    canned = _canned_commands(pts, V_CRUISE, DT, n_steps)
    x0, y0, yaw0, _ = pts[0]
    be = BicycleBackend(BicycleState(x0, y0, yaw0, V_CRUISE), PLANT_P)
    be.attach_lidar(SimLidar2D(LandmarkMap.from_csv(MAP_DIR / "landmarks.csv"), seed=seed))

    def gt():  # simulated sensors only
        s = be.state
        return (s.x, s.y, s.yaw, s.v)

    ekf = EkfLoc(gt, seed=seed)
    every = int(round(1.0 / (SCAN_HZ * DT)))
    out, err = [], []
    for k, (delta, accel) in enumerate(canned):
        est = ekf.estimate(int(round(k * DT * 1e9)))
        if k % every == 0:
            st = be.state
            p = be.lidar.points(be.lidar_scan())
            c, sn = math.cos(est.theta), math.sin(est.theta)
            out.append(np.column_stack([c * p[:, 0] - sn * p[:, 1] + est.x, sn * p[:, 0] + c * p[:, 1] + est.y]))
            err.append(math.hypot(est.x - st.x, est.y - st.y))
        be.set_command(delta, accel)
        be.step(DT)
    return np.vstack(out), np.array(err)


def build(seed: int = RECORD_SEED) -> list[tuple]:
    vox = asbuilt.voxelize(record_lap(seed)[0])
    return [r for c in asbuilt.CELL_SIZES_M for r in asbuilt.cells(vox, c)]


def write_rows(rows: list[tuple], path: Path = OUT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(asbuilt.HEADER)
        for c, ix, iy, n, mx, my, cxx, cxy, cyy in rows:
            w.writerow([f"{c:.1f}", ix, iy, n, f"{mx:.6f}", f"{my:.6f}", f"{cxx:.6e}", f"{cxy:.6e}", f"{cyy:.6e}"])
    return path


def read_cells(path: Path, cell: float = METRIC_CELL_M) -> dict[tuple[int, int], tuple[float, float]]:
    with path.open(newline="") as f:
        return {(int(r["ix"]), int(r["iy"])): (float(r["mean_x"]), float(r["mean_y"]))
                for r in csv.DictReader(f) if float(r["cell_m"]) == cell}


def map_error(recorded: Path = OUT_PATH, reference: Path = ASBUILT_PATH) -> dict:
    """The metric of the module docstring, on the METRIC_CELL_M cells."""
    rec, ref = read_cells(recorded), read_cells(reference)
    common = sorted(set(rec) & set(ref))
    off = np.array([math.hypot(rec[k][0] - ref[k][0], rec[k][1] - ref[k][1]) for k in common])
    return {"n_recorded": len(rec), "n_asbuilt": len(ref), "n_common": len(common),
            "frac_recorded_in_asbuilt": len(common) / len(rec), "frac_asbuilt_in_recorded": len(common) / len(ref),
            "offset_median": float(np.median(off)), "offset_p95": float(np.percentile(off, 95)),
            "offset_max": float(off.max())}


def main() -> None:
    _, err = record_lap()
    out = write_rows(build())
    print(f"wrote {out}")
    print(f"recording pose error (EKF vs ground truth at {len(err)} scans): rms {np.sqrt(np.mean(err**2)):.4f} m, "
          f"max {err.max():.4f} m")
    m = map_error()
    print(f"{METRIC_CELL_M} m cells: recorded {m['n_recorded']}, as-built {m['n_asbuilt']}, common {m['n_common']}; "
          f"recorded in as-built {m['frac_recorded_in_asbuilt']:.4f}, as-built in recorded "
          f"{m['frac_asbuilt_in_recorded']:.4f}; centroid offset median {m['offset_median']:.4f} m, "
          f"p95 {m['offset_p95']:.4f} m, max {m['offset_max']:.4f} m")


if __name__ == "__main__":
    main()
