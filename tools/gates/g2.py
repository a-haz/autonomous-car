"""Run the G2 gate on the Python NDT stand-in and print a per-seed table.

Runs both cases of brains/modular/autocar_plan/test/test_g2_gate.py (the
nominal lap with a 2 s loc_drop, and the same lap with GNSS off after the
first second so NDT is the only absolute fix) on the three G1 seeds, and
prints max and RMS lateral error (rear and front axle), collisions, final
state, time in DEGRADED and the NDT accepted, gate-rejected,
not-converged and slow counts, then whether each run meets the G2 pass
rule of that test. Exits non-zero if any run fails.

This is the Python v0 matcher with the built cell map, not the ndt_omp pin
with ndt.pcd, so it is not the final G2 pass.
"""
from __future__ import annotations

import configparser
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cfg = configparser.ConfigParser()
cfg.read(ROOT / "pytest.ini")
for sub in cfg["pytest"]["pythonpath"].split() + ["brains/modular/autocar_plan/test"]:
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import test_g2_gate as g2  # noqa: E402


def main() -> int:
    print("G2 gate, Python NDT stand-in, built cell map, ndt_r=fixed")
    hdr = (f"{'run':<9}{'seed':>5}{'rear max':>10}{'rear rms':>10}{'front max':>11}{'front rms':>11}"
           f"{'coll':>6}{'final':>9}{'DEG s':>7}{'acc':>6}{'rej':>5}{'nc':>4}{'slow':>6}  pass")
    print(hdr)
    ok = True
    for gnss_off in (False, True):
        for seed, frac, off in g2.PARAMS:
            r = g2.run_gate(seed, frac, off, gnss_off)
            try:
                g2.check(r)
                passed = "yes"
            except AssertionError:
                passed, ok = "NO", False
            print(f"{r['run']:<9}{seed:>5}{r['max_rear']:>10.4f}{r['rms_rear']:>10.4f}{r['max_front']:>11.4f}"
                  f"{r['rms_front']:>11.4f}{r['collisions']:>6}{r['final']:>9}{r['deg_s']:>7.2f}{r['ndt_acc']:>6}"
                  f"{r['ndt_rej']:>5}{r['ndt_nc']:>4}{r['ndt_slow']:>6}  {passed}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
