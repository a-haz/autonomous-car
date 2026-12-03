"""tools/gates/g2_ndt_trace.py logs every NDT attempt and only observes.

Rule, written before running: on one G2 GNSS-off lap (seed 0, unchanged
world, gate clock) the trace
- has one record per NDT attempt: as many records as the EKF counted
  accepted + rejected + not converged + slow, and per result the same
  number as the matching counter,
- does not change the run: every field of run_gate equals the untraced
  run, apart from the informational wall-clock fields,
- is consistent with the EKF rules: every accepted record has reason "ok"
  and a NIS at most CHI2_GATE_3DOF, every rejected record a NIS over it,
  every not-converged record a reason other than "ok", and no slow record
  on the gate clock,
- has n_in_cells and n_inliers at most n_points, and finite, non-negative
  errors and standard deviations.
"""
from __future__ import annotations

import math
import sys

from autocar_loc.ekf import CHI2_GATE_3DOF

import test_g2_gate as g2
from test_g1_closed_loop import ROOT

sys.path.insert(0, str(ROOT / "tools" / "gates"))
import g2_ndt_trace as tr  # noqa: E402


def test_trace_logs_every_attempt_and_only_observes():
    seed, frac, off = g2.PARAMS[0]
    plain = g2.run_gate(seed, frac, off, gnss_off=True)
    r, log = tr.trace(seed, level=None)
    print("\n" + tr.summary(r, log))
    counts = {k: sum(e["result"] == k for e in log) for k in ("accepted", "rejected", "not_converged", "slow")}
    assert len(log) == r["ndt_acc"] + r["ndt_rej"] + r["ndt_nc"] + r["ndt_slow"] > 0
    assert counts == {"accepted": r["ndt_acc"], "rejected": r["ndt_rej"], "not_converged": r["ndt_nc"],
                      "slow": r["ndt_slow"]}
    skip = {"wall_slow", "wall_max_ms", "states", "t"}
    assert {k: v for k, v in r.items() if k not in skip} == {k: v for k, v in plain.items() if k not in skip}
    assert r["states"] == plain["states"]
    assert (r["t"] == plain["t"]).all()
    for e in log:
        if e["result"] == "accepted":
            assert e["reason"] == "ok" and e["nis"] <= CHI2_GATE_3DOF
        elif e["result"] == "rejected":
            assert e["nis"] > CHI2_GATE_3DOF
        elif e["result"] == "not_converged":
            assert e["reason"] != "ok"
        assert e["result"] != "slow"
        assert e["n_in_cells"] <= e["n_points"] and e["n_inliers"] <= e["n_points"]
        for k in ("prior_err", "match_err", "post_err", "sig_x", "sig_y", "sig_yaw", "r_x", "r_y", "r_yaw"):
            assert math.isfinite(e[k]) and e[k] >= 0.0
