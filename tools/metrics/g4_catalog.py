"""Run the locked PR-08 scenario catalog across 3 seeds and print a ScenarioScore table.

Runs cut_in, red_light, and lost_loc from scenarios/catalog.yaml on seeds 0, 1, 2
for Brain A in --mode centerline, --mode lattice, or --mode both (default), and
exits non-zero if any expected-passing run fails.
"""
from __future__ import annotations

import argparse
import configparser
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cfg = configparser.ConfigParser()
cfg.read(ROOT / "pytest.ini")
for sub in cfg["pytest"]["pythonpath"].split() + [
    "brains/modular/autocar_plan/test",
    "scenarios/autocar_scenario_runner/test",
]:
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from autocar_scenario_runner.score import ScenarioScore, load_catalog  # noqa: E402
import test_cut_in as cut_in_mod  # noqa: E402
import test_lost_loc as lost_loc_mod  # noqa: E402
import test_red_light as red_light_mod  # noqa: E402

CATALOG = ROOT / "scenarios" / "catalog.yaml"


@dataclass(frozen=True, slots=True)
class CatalogRow:
    mode: str
    scenario: str
    seed: int
    score: ScenarioScore
    detail: str


def run_one(mode: str, scenario: str, seed: int) -> CatalogRow:
    if scenario == "cut_in":
        r = cut_in_mod.run_cut_in(seed, planner_mode=mode)
        sc = r["sc"]
        detail = f"gap={r['min_gap']:.3f}m rss={r['rss_holds']} slams={sc.planner_slams}"
    elif scenario == "red_light":
        r = red_light_mod.run_red_light(seed, planner_mode=mode)
        sc = r["sc"]
        notes = dict(n.split("=", 1) for n in sc.notes if "=" in n)
        detail = f"stop_gap={notes.get('stop_gap_m', 'none')}m lap={r['lap_done']}"
    elif scenario == "lost_loc":
        sc, _, _ = lost_loc_mod.run_lost_loc(seed, planner_mode=mode)
        detail = f"exc={sc.excursion_m:.4f}m"
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    return CatalogRow(mode=mode, scenario=scenario, seed=seed, score=sc, detail=detail)


def format_table(rows: list[CatalogRow]) -> str:
    hdr = (
        f"{'mode':<11}{'scenario':<11}{'seed':>5}{'pass':>6}{'coll':>6}{'red':>5}"
        f"{'unheld':>8}{'holds':>7}{'max_lat':>9}{'jerk':>10}{'time_s':>8}  detail"
    )
    lines = [hdr]
    for row in rows:
        sc = row.score
        lines.append(
            f"{row.mode:<11}{row.scenario:<11}{row.seed:>5}{'yes' if sc.passed else 'NO':>6}"
            f"{sc.collisions:>6}{sc.red_light_violations:>5}{sc.loc_lost_unheld:>8}"
            f"{sc.gate_holds:>7}{sc.max_lat_err_m:>9.4f}{sc.max_long_jerk:>10.4f}"
            f"{sc.time_s:>8.2f}  {row.detail}"
        )
    return "\n".join(lines)


def run_catalog(modes: tuple[str, ...]) -> tuple[list[CatalogRow], int]:
    cat = load_catalog(CATALOG)
    rows = [
        run_one(mode, scenario, seed)
        for mode in modes
        for scenario in cat.scenario_ids
        for seed in cat.seeds
    ]
    ok = all(r.score.passed for r in rows)
    return rows, (0 if ok else 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("centerline", "lattice", "both"), default="both",
                    help="planner mode to evaluate (default: both)")
    args = ap.parse_args(argv)
    modes = ("centerline", "lattice") if args.mode == "both" else (args.mode,)
    print(f"G4 catalog metrics ({CATALOG.name}, modes={','.join(modes)})")
    rows, rc = run_catalog(modes)
    print(format_table(rows))
    passed = sum(r.score.passed for r in rows)
    print(f"summary: {passed}/{len(rows)} passed")
    return rc


if __name__ == "__main__":
    sys.exit(main())
