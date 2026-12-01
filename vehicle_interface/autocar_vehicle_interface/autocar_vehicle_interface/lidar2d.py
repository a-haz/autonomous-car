"""Simulated 2D lidar for the bicycle twin (PR-06b). Pure Python + numpy.

Raycasts a LandmarkMap (round poles and wall segments, for example
maps/figure8_v0/landmarks.csv) from the true pose. Range noise is Gaussian
with sigma_range; each beam is dropped (returned as NaN) with probability
dropout. Beams that hit nothing within range_max are NaN too.

The lidar owns its own seeded numpy Generator, so attaching it to a
BicycleBackend draws nothing from any other random stream and leaves the
existing G1 and G2 runs unchanged. It is opt-in: the backend has no lidar
unless one is attached.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

LIDAR_HZ = 10.0
N_BEAMS = 360
RANGE_MIN_M = 0.3
RANGE_MAX_M = 30.0
SIGMA_RANGE_M = 0.02
DROPOUT = 0.05


@dataclass(frozen=True)
class LandmarkMap:
    poles: NDArray[np.float64]  # (P, 3): x, y, radius
    walls: NDArray[np.float64]  # (W, 4): x0, y0, x1, y1

    @classmethod
    def from_csv(cls, path: Path) -> "LandmarkMap":
        poles, walls = [], []
        with Path(path).open(newline="") as f:
            for r in csv.DictReader(f):
                if r["kind"] == "pole":
                    poles.append((float(r["x0"]), float(r["y0"]), float(r["radius"])))
                elif r["kind"] == "wall":
                    walls.append((float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"])))
                else:
                    raise ValueError(f"unknown landmark kind {r['kind']!r}")
        return cls(np.array(poles, float).reshape(-1, 3), np.array(walls, float).reshape(-1, 4))

    def sample_points(self, spacing: float = 0.05) -> NDArray[np.float64]:
        """Dense points on every surface: the NDT target cloud."""
        out = []
        for x, y, r in self.poles:
            n = max(8, int(math.ceil(2.0 * math.pi * r / spacing)))
            a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            out.append(np.column_stack([x + r * np.cos(a), y + r * np.sin(a)]))
        for x0, y0, x1, y1 in self.walls:
            n = max(2, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / spacing)) + 1)
            t = np.linspace(0.0, 1.0, n)
            out.append(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]))
        return np.vstack(out) if out else np.zeros((0, 2))


@dataclass(frozen=True)
class Lidar2DParams:
    n_beams: int = N_BEAMS
    range_min: float = RANGE_MIN_M
    range_max: float = RANGE_MAX_M
    sigma_range: float = SIGMA_RANGE_M
    dropout: float = DROPOUT


class SimLidar2D:
    def __init__(self, lmap: LandmarkMap, params: Lidar2DParams | None = None,
                 seed: int | None = None) -> None:
        self.map = lmap
        self.params = params or Lidar2DParams()
        p = self.params
        if p.n_beams < 1 or p.range_max <= p.range_min or p.sigma_range < 0.0 or not 0.0 <= p.dropout < 1.0:
            raise ValueError("bad lidar params")
        self.angles = np.arange(p.n_beams) * (2.0 * math.pi / p.n_beams) - math.pi
        self._rng = np.random.default_rng(seed)

    def true_ranges(self, x: float, y: float, yaw: float) -> NDArray[np.float64]:
        """Noise-free first-hit range per beam, inf where nothing is hit."""
        a = self.angles + yaw
        d = np.column_stack([np.cos(a), np.sin(a)])  # (B, 2)
        best = np.full(len(a), np.inf)
        if len(self.map.poles):
            c = self.map.poles[:, :2] - np.array([x, y])  # (P, 2)
            r = self.map.poles[:, 2]
            b = d @ c.T  # (B, P) projection of centre on beam
            disc = b * b - (np.sum(c * c, axis=1) - r * r)[None, :]
            t = b - np.sqrt(np.where(disc >= 0.0, disc, np.inf))
            t = np.where((disc >= 0.0) & (t > 0.0), t, np.inf)
            best = np.minimum(best, t.min(axis=1))
        if len(self.map.walls):
            p0 = self.map.walls[:, :2] - np.array([x, y])
            e = self.map.walls[:, 2:] - self.map.walls[:, :2]  # (W, 2)
            den = d[:, 0:1] * e[None, :, 1] - d[:, 1:2] * e[None, :, 0]  # cross(d, e)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (p0[None, :, 0] * e[None, :, 1] - p0[None, :, 1] * e[None, :, 0]) / den
                u = (p0[None, :, 0] * d[:, 1:2] - p0[None, :, 1] * d[:, 0:1]) / den
            ok = (np.abs(den) > 1e-12) & (t > 0.0) & (u >= 0.0) & (u <= 1.0)
            best = np.minimum(best, np.where(ok, t, np.inf).min(axis=1))
        return best

    def scan(self, x: float, y: float, yaw: float) -> NDArray[np.float64]:
        """Ranges per beam (sensor frame = vehicle frame), NaN for no return."""
        p = self.params
        r = self.true_ranges(x, y, yaw)
        noise = self._rng.standard_normal(len(r)) * p.sigma_range
        drop = self._rng.random(len(r)) < p.dropout
        r = r + noise
        bad = ~np.isfinite(r) | drop | (r < p.range_min) | (r > p.range_max)
        return np.where(bad, np.nan, r)

    def points(self, ranges: NDArray[np.float64]) -> NDArray[np.float64]:
        """Valid returns as (N, 2) points in the sensor frame."""
        ok = np.isfinite(ranges)
        return np.column_stack([ranges[ok] * np.cos(self.angles[ok]),
                                ranges[ok] * np.sin(self.angles[ok])])


# Map-change perturbation (PR-06b robustness). The world the simulated lidar
# scans differs from the map the matcher uses: some poles moved, some
# removed, and at the strong level unmapped boxes beside the track. It
# draws from its own seeded Generator, separate from the lidar noise.
MAP_CHANGE_LEVELS = {
    # level: (share of poles moved, max move m, share of poles removed, boxes added)
    "mild": (0.20, 0.3, 0.10, 0),
    "strong": (0.40, 0.6, 0.25, 6),
}
BOX_SIZE_M = 1.0
BOX_LATERAL_M = 3.0


def perturb_map(lmap: LandmarkMap, level: str, seed: int,
                centerline_xy: NDArray[np.float64] | None = None,
                min_box_clear_m: float = 1.775) -> tuple[LandmarkMap, list[tuple[float, float, float]]]:
    """Return (perturbed world, boxes as (x, y, yaw) centres).

    Poles are shuffled once: the first round(share_removed * P) are removed,
    the next round(share_moved * P) are moved by a distance drawn uniformly
    in [0, max_move] in a uniform random direction. Boxes (BOX_SIZE_M
    square, added as four wall segments) are centred BOX_LATERAL_M left or
    right of an evenly spread set of centerline samples, and a candidate is
    skipped if its centre is closer than min_box_clear_m to the centerline
    or closer than 1.0 m to a pole.
    """
    moved_share, max_move, removed_share, n_boxes = MAP_CHANGE_LEVELS[level]
    rng = np.random.default_rng(seed)
    poles = lmap.poles.copy()
    p = len(poles)
    order = rng.permutation(p)
    n_rm, n_mv = int(round(removed_share * p)), int(round(moved_share * p))
    rm, mv = order[:n_rm], order[n_rm:n_rm + n_mv]
    ang = rng.uniform(-math.pi, math.pi, len(mv))
    dist = rng.uniform(0.0, max_move, len(mv))
    poles[mv, 0] += dist * np.cos(ang)
    poles[mv, 1] += dist * np.sin(ang)
    poles = np.delete(poles, rm, axis=0)
    walls = [lmap.walls]
    boxes: list[tuple[float, float, float]] = []
    if n_boxes:
        if centerline_xy is None:
            raise ValueError("boxes need the centerline")
        cl = np.asarray(centerline_xy, float)
        n = len(cl)
        start = int(rng.integers(0, n))
        for k in range(4 * n_boxes):
            if len(boxes) == n_boxes:
                break
            i = (start + k * n // (4 * n_boxes)) % n  # candidates spread over the lap
            a, b = cl[i], cl[(i + 1) % n]
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            side = 1.0 if rng.random() < 0.5 else -1.0
            cx = a[0] - side * BOX_LATERAL_M * math.sin(yaw)
            cy = a[1] + side * BOX_LATERAL_M * math.cos(yaw)
            if np.min(np.hypot(cl[:, 0] - cx, cl[:, 1] - cy)) < min_box_clear_m:
                continue
            if len(poles) and np.min(np.hypot(poles[:, 0] - cx, poles[:, 1] - cy)) < 1.0:
                continue
            if any(math.hypot(cx - bx, cy - by) < 10.0 for bx, by, _ in boxes):
                continue
            h = 0.5 * BOX_SIZE_M
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [(cx + c * u - s * v, cy + s * u + c * v) for u, v in ((-h, -h), (h, -h), (h, h), (-h, h))]
            walls.append(np.array([(*corners[j], *corners[(j + 1) % 4]) for j in range(4)]))
            boxes.append((cx, cy, yaw))
    return LandmarkMap(poles, np.vstack(walls)), boxes
