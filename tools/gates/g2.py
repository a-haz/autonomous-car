"""Run the G2 gate on the Python NDT stand-in and print a per-seed table.

Runs both cases of brains/modular/autocar_plan/test/test_g2_gate.py (the
nominal lap with a 2 s loc_drop, and the same lap with GNSS off after the
first second so NDT is the only absolute fix) on the three G1 seeds, and
prints max and RMS lateral error (rear and front axle), collisions, final
state, time in DEGRADED and the NDT accepted, gate-rejected,
not-converged and slow counts, then whether each run meets the G2 pass
rule of that test. Exits non-zero if any run fails.

With --map-change it instead runs the GNSS-off lap with the lidar world
changed from the map (test_g2_map_change.py: mild and strong levels) and
adds the max position error against ground truth, over the whole lap and
after the first second. The strong level is a known failure.

The verdict uses the deterministic gate clock of test_g2_gate.py
(GateClock): every NDT match counts as 10 ms, under the 30 ms budget, so
the result depends only on the seed. The "wall slow" column is the number
of matches that really took over 30 ms on this machine, for information
only; it does not change the verdict. The real budget is checked by
test_ndt_timing_ci.py, tools/bench/ndt_latency.py and the slow-clock tests
in test_g2_ndt_budget.py.

With --map recorded the matcher target is
maps/figure8_v0/ndt_cells_recorded.csv, built by tools/maps/record_ndt_map.py
from a recorded open-loop lap placed at EKF poses, instead of the as-built
ndt_cells.csv (scans placed at ground truth). The default is as-built.

This is the Python v0 matcher with the built cell map, not the ndt_omp pin
with ndt.pcd, so it is not the final G2 pass.
"""
from __future__ import annotations

import argparse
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
from autocar_loc.ndt2d import Ndt2D  # noqa: E402

MAPS = {"as-built": g2.MAP_DIR / "ndt_cells.csv", "recorded": g2.MAP_DIR / "ndt_cells_recorded.csv"}


def _passed(r: dict) -> bool:
    try:
        g2.check(r)
        return True
    except AssertionError:
        return False


def map_change() -> int:
    import test_g2_map_change as mc

    print("G2 map change, GNSS off after 1 s, Python NDT stand-in, built cell map unchanged, ndt_r=fixed, "
          "verdict on the gate clock")
    hdr = (f"{'level':<8}{'seed':>5}{'rear max':>10}{'rear rms':>10}{'front max':>11}{'front rms':>11}"
           f"{'coll':>6}{'final':>9}{'DEG s':>7}{'acc':>6}{'rej':>5}{'nc':>6}{'slow':>6}"
           f"{'pos err':>9}{'>1 s':>8}  pass  wall slow")
    print(hdr)
    ok = True
    for level in ("mild", "strong"):
        for seed, frac, off in g2.PARAMS:
            r = mc.run_changed(level, seed, frac, off)
            passed = _passed(r)
            ok = ok and passed
            print(f"{level:<8}{seed:>5}{r['max_rear']:>10.4f}{r['rms_rear']:>10.4f}{r['max_front']:>11.4f}"
                  f"{r['rms_front']:>11.4f}{r['collisions']:>6}{r['final']:>9}{r['deg_s']:>7.2f}{r['ndt_acc']:>6}"
                  f"{r['ndt_rej']:>5}{r['ndt_nc']:>6}{r['ndt_slow']:>6}{r['max_pos_err']:>9.4f}"
                  f"{r['max_pos_err_1s']:>8.4f}  {'yes' if passed else 'NO':<4}  {r['wall_slow']}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Clock: the pass/fail verdict uses the deterministic gate clock (every NDT match counts as "
               f"{g2.NOMINAL_MATCH_S * 1e3:.0f} ms, under the 30 ms budget), not the wall clock. The 'wall slow' "
               "column counts matches that really took over 30 ms here, for information only.")
    ap.add_argument("--map-change", action="store_true",
                    help="run the GNSS-off lap with the mild and strong map-change worlds")
    ap.add_argument("--map", choices=sorted(MAPS), default="as-built",
                    help="NDT cell map the matcher uses: as-built (ndt_cells.csv, default) or recorded "
                         "(ndt_cells_recorded.csv from tools/maps/record_ndt_map.py)")
    args = ap.parse_args()
    if args.map != "as-built":
        g2._NDT = Ndt2D.from_cell_map(MAPS[args.map])
    if args.map_change:
        return map_change()
    print(f"G2 gate, Python NDT stand-in, {MAPS[args.map].name}, ndt_r=fixed, verdict on the gate clock")
    hdr = (f"{'run':<9}{'seed':>5}{'rear max':>10}{'rear rms':>10}{'front max':>11}{'front rms':>11}"
           f"{'coll':>6}{'final':>9}{'DEG s':>7}{'acc':>6}{'rej':>5}{'nc':>6}{'slow':>6}  pass  wall slow")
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
                  f"{r['ndt_rej']:>5}{r['ndt_nc']:>6}{r['ndt_slow']:>6}  {passed:<4}  {r['wall_slow']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
