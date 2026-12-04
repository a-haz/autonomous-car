"""tools/maps/record_ndt_map.py: deterministic, and the checked-in file is its output.

Rule, written before running:
- two builds with RECORD_SEED in one process give identical rows,
- the checked-in maps/figure8_v0/ndt_cells_recorded.csv is exactly what
  write_rows writes for that build (so it is reproducible, byte for byte),
- the file has the ndt_cells.csv header, every row has a cell size from
  CELL_SIZES_M, a voxel count of at least MIN_CELL_VOXELS and a symmetric
  covariance with non-negative diagonal (positive semidefinite up to the
  rounding of the written digits, added after the first run), every cell size is present, each
  cell size has between half and twice the as-built cell count, and the
  file is under 1 MB,
- Ndt2D.from_cell_map loads it,
- the recording is placed at EKF poses: its pose error against ground
  truth is not zero (scans at ground truth would give exactly zero).
"""
from __future__ import annotations

import csv
import sys

from autocar_loc.ndt2d import MIN_CELL_VOXELS, PASSES, Ndt2D

from test_g1_closed_loop import ROOT

sys.path.insert(0, str(ROOT / "tools" / "maps"))
import record_ndt_map as rec  # noqa: E402


def _rows(path):
    with path.open(newline="") as f:
        r = csv.reader(f)
        return next(r), list(r)


def test_recorded_map_is_deterministic_and_checked_in(tmp_path):
    a, b = rec.build(), rec.build()
    assert a == b
    fresh = rec.write_rows(a, tmp_path / "fresh.csv")
    assert fresh.read_bytes() == rec.OUT_PATH.read_bytes()


def test_recorded_map_format_and_size():
    header, rows = _rows(rec.OUT_PATH)
    assert tuple(header) == rec.asbuilt.HEADER
    _, ref_rows = _rows(rec.ASBUILT_PATH)
    sizes = rec.asbuilt.CELL_SIZES_M
    for c in sizes:
        n = sum(float(r[0]) == c for r in rows)
        n_ref = sum(float(r[0]) == c for r in ref_rows)
        assert n_ref / 2 <= n <= 2 * n_ref, (c, n, n_ref)
    for r in rows:
        assert float(r[0]) in sizes and int(r[3]) >= MIN_CELL_VOXELS
        cxx, cxy, cyy = float(r[6]), float(r[7]), float(r[8])
        # rank-1 cells (collinear centroids) sit on the boundary; the 7 significant
        # digits in the file can push them over by about 1e-6 relative
        assert cxx >= 0.0 and cyy >= 0.0 and cxy * cxy <= cxx * cyy * (1.0 + 1e-5) + 1e-15
    assert rec.OUT_PATH.stat().st_size < 1_000_000
    assert len(Ndt2D.from_cell_map(rec.OUT_PATH).grids) == len(PASSES)


def test_recording_uses_estimated_poses():
    _, err = rec.record_lap()
    assert len(err) > 0 and err.max() > 0.0
