"""Trace every NDT attempt of one G2 lap, for diagnosis.

Runs one lap of the G2 gate (test_g2_gate.run_gate, GNSS off after the
first second, 2 s loc_drop at 30 s, deterministic gate clock) and, with
--level, in the map-change world of test_g2_map_change. For every NDT
attempt it records:

- t, the EKF stamp in s, and the supervisor state at that tick,
- result: accepted, rejected (NIS gate), slow, or not_converged with the
  matcher's reason (not settled, too few inliers, low fitness, degenerate,
  too few points),
- score: the NDT score of the final pass at the returned pose, and the
  iteration count over all passes,
- n_points (scan returns), n_in_cells (points that fall in a valid cell of
  the final 1.0 m grid at the returned pose), n_in_cells_gt (the same at
  the ground-truth pose), n_inliers and fitness as the matcher counts them,
- nis, the 3-DOF gate value (empty when the match did not get that far),
- prior_err, match_err, post_err: position error against ground truth of
  the EKF prior, the returned match pose and the EKF after the attempt, in
  m, and match_yaw_err in rad,
- sig_x, sig_y, sig_yaw: EKF prior standard deviations, and r_x, r_y,
  r_yaw: standard deviations of the matcher's fixed covariance.

It only observes. The EKF, the matcher and the scoring run exactly as in
the gate; the trace reads ground truth after the fact and is never fed
back. Writes a CSV with --csv and prints a summary and the state timeline.
"""
from __future__ import annotations

import argparse
import configparser
import csv
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_cfg = configparser.ConfigParser()
_cfg.read(ROOT / "pytest.ini")
for _sub in _cfg["pytest"]["pythonpath"].split() + ["brains/modular/autocar_plan/test"]:
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_g2_gate as g2  # noqa: E402
import test_g2_map_change as mc  # noqa: E402

FIELDS = ("t", "state", "result", "reason", "score", "iterations", "n_points", "n_in_cells", "n_in_cells_gt",
          "n_inliers", "fitness", "nis", "prior_err", "match_err", "match_yaw_err", "post_err",
          "sig_x", "sig_y", "sig_yaw", "r_x", "r_y", "r_yaw")


def _in_cells(ndt, pts: np.ndarray, pose: tuple[float, float, float]) -> int:
    g = ndt.grids[-1]
    q, _ = ndt._transform(pts, *pose)
    ij = np.floor((q - g.origin) / g.cell).astype(np.int64)
    nx, ny = g.shape
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
    k = np.where(inside, ij[:, 0] * ny + ij[:, 1], 0)
    return int(np.sum(inside & g.valid[k]))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def tracing_ekf(log: list[dict]):
    """EkfLoc subclass that appends one record per NDT attempt to log."""

    class TracingEkfLoc(g2.EkfLoc):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if self.scan is not None:
                inner = self.scan

                def scan():
                    self._trace_pts = np.asarray(inner(), float).reshape(-1, 2)
                    return self._trace_pts

                self.scan = scan

        def _ndt_update(self) -> bool:
            from autocar_loc.ekf import STH, SX, SY
            gx, gy, gyaw, _ = (float(c) for c in self.gt())
            prior = self.s.copy()
            sig = np.sqrt(np.diag(self.P)[[SX, SY, STH]])
            before = (self.n_ndt_accepted, self.n_ndt_rejected, self.n_ndt_not_converged, self.n_ndt_slow)
            self.last_ndt_nis = None
            ok = super()._ndt_update()
            after = (self.n_ndt_accepted, self.n_ndt_rejected, self.n_ndt_not_converged, self.n_ndt_slow)
            res, pts = self.last_ndt, self._trace_pts
            kind = ("accepted", "rejected", "not_converged", "slow")[[a != b for a, b in zip(before, after)].index(True)]
            assert ok == (kind == "accepted")
            pose = (res.x, res.y, res.yaw)
            score = self.ndt._eval(self.ndt.grids[-1], pts, pose, need_derivs=False)[0] if len(pts) else 0.0
            rsd = np.sqrt(np.clip(np.diag(np.asarray(res.cov, float)), 0.0, None))
            log.append({
                "t": self.stamp_ns * 1e-9, "result": kind, "reason": res.reason, "score": score,
                "iterations": res.iterations, "n_points": res.n_points, "n_in_cells": _in_cells(self.ndt, pts, pose),
                "n_in_cells_gt": _in_cells(self.ndt, pts, (gx, gy, gyaw)), "n_inliers": res.n_inliers,
                "fitness": res.fitness, "nis": self.last_ndt_nis,
                "prior_err": math.hypot(prior[SX] - gx, prior[SY] - gy),
                "match_err": math.hypot(res.x - gx, res.y - gy), "match_yaw_err": _wrap(res.yaw - gyaw),
                "post_err": math.hypot(self.s[SX] - gx, self.s[SY] - gy),
                "sig_x": sig[0], "sig_y": sig[1], "sig_yaw": sig[2], "r_x": rsd[0], "r_y": rsd[1], "r_yaw": rsd[2],
            })
            return ok

    return TracingEkfLoc


@contextmanager
def _tracing(log: list[dict]):
    saved = g2.EkfLoc
    g2.EkfLoc = tracing_ekf(log)
    try:
        yield
    finally:
        g2.EkfLoc = saved


def trace(seed: int, level: str | None = "strong") -> tuple[dict, list[dict]]:
    """One G2 GNSS-off lap with every NDT attempt logged. level None is the unchanged world."""
    _, frac, off = g2.PARAMS[seed]
    log: list[dict] = []
    with _tracing(log):
        r = mc.run_changed(level, seed, frac, off) if level else g2.run_gate(seed, frac, off, gnss_off=True)
    state_at = dict(zip(np.round(r["t"], 6), (s.name for s in r["states"])))
    for e in log:
        e["state"] = state_at.get(round(e["t"], 6), "")
    return r, log


def timeline(r: dict) -> str:
    out, prev = [], None
    for st, t in zip(r["states"], r["t"]):
        if st is not prev:
            out.append(f"{st.name}@{t:.2f}")
            prev = st
    return " ".join(out)


def summary(r: dict, log: list[dict]) -> str:
    kinds: dict[str, int] = {}
    for e in log:
        k = e["result"] if e["result"] != "not_converged" else f"not_converged ({e['reason']})"
        kinds[k] = kinds.get(k, 0) + 1
    return (f"attempts={len(log)} " + " ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
            + f"\nfinal={r['final']} lap={r['lap_done']} timeline: {timeline(r)}")


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0, choices=range(len(g2.PARAMS)))
    ap.add_argument("--level", default="strong", help="map-change level (mild, strong) or 'none'")
    ap.add_argument("--csv", type=Path, help="write every attempt to this CSV")
    ap.add_argument("--show", type=float, nargs=2, metavar=("T0", "T1"), help="print the attempts in [T0, T1] s")
    a = ap.parse_args()
    r, log = trace(a.seed, None if a.level == "none" else a.level)
    print(f"G2 NDT trace, level={a.level} seed={a.seed}, gate clock")
    print(summary(r, log))
    if a.csv:
        with a.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows([[_fmt(e[k]) for k in FIELDS] for e in log])
    if a.show:
        print(" ".join(FIELDS))
        for e in log:
            if a.show[0] <= e["t"] <= a.show[1]:
                print(" ".join(_fmt(e[k]) for k in FIELDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
