"""PR-08 G4 lattice catalog integration tests and tools/metrics/g4_catalog CLI test."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from autocar_scenario_runner.lost_loc import EXCURSION_BAR_M
from autocar_scenario_runner.score import ScenarioScore, load_catalog

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "brains" / "modular" / "autocar_plan" / "test"))
sys.path.insert(0, str(ROOT / "tools" / "metrics"))
import g4_catalog  # noqa: E402
import test_cut_in as ci_test  # noqa: E402
import test_g1_closed_loop as g1  # noqa: E402
import test_lost_loc as ll_test  # noqa: E402
import test_red_light as rl_test  # noqa: E402

CATALOG = ROOT / "scenarios" / "catalog.yaml"
SEEDS = load_catalog(CATALOG).seeds


@pytest.mark.parametrize("seed", SEEDS)
def test_lattice_cut_in_passes(seed: int) -> None:
    r = ci_test.run_cut_in(seed, planner_mode="lattice")
    sc = r["sc"]
    print(ci_test._line("A-lattice", seed, r))
    assert sc.collisions == 0
    assert sc.planner_slams == 0
    assert sc.max_lat_err_m <= g1.LAT_ERR_BAR_M
    assert sc.passed


@pytest.mark.parametrize("seed", SEEDS)
def test_lattice_red_light_passes(seed: int) -> None:
    r = rl_test.run_red_light(seed, planner_mode="lattice")
    sc, smp, inj = r["sc"], r["samples"], r["inj"]
    notes = dict(n.split("=", 1) for n in sc.notes if "=" in n)
    t_cross = rl_test._cross_t(smp, inj.t_green) if inj.t_green is not None else None
    t_moving = next((s.t for s in smp if inj.t_green is not None and s.t >= inj.t_green and s.v >= 0.5), None)
    red_d = next((s.line_d for s in smp if s.t >= inj.t_red), None) if inj.t_red is not None else None
    print(f"\nPR-08 red_light A-lattice seed={seed}: passed={sc.passed} violations={sc.red_light_violations} "
          f"red_at={inj.t_red} s (line_d {red_d}) stop_gap={notes['stop_gap_m']} m green_at={inj.t_green} s "
          f"moving_after_green={None if t_moving is None else round(t_moving - inj.t_green, 2)} s "
          f"crossed_after_green={None if t_cross is None else round(t_cross - inj.t_green, 2)} s "
          f"jerk={sc.max_long_jerk:.4f} collisions={sc.collisions} max_lat={sc.max_lat_err_m:.4f} "
          f"lap={r['lap_done']} t={sc.time_s:.2f} s")
    assert sc.red_light_violations == 0
    assert notes["stop_gap_m"] != "none" and float(notes["stop_gap_m"]) > 0.0
    assert sc.collisions == 0
    assert sc.max_long_jerk <= rl_test.MAX_JERK
    assert inj.t_green is not None and t_cross is not None and r["lap_done"]
    assert sc.passed


@pytest.mark.parametrize("seed", SEEDS)
def test_lattice_lost_loc_passes(seed: int) -> None:
    sc, r, _ = ll_test.run_lost_loc(seed, planner_mode="lattice")
    print(ll_test._line("A-lattice", sc, r))
    notes = dict(n.split("=", 1) for n in sc.notes if "=" in n)
    states = set(notes["states_after_inject"].split(","))
    assert sc.loc_lost_unheld == 0
    assert states & {"DEGRADED", "HOLD"} and states <= {"RUNNING", "DEGRADED", "HOLD"}
    assert sc.excursion_m < EXCURSION_BAR_M
    assert abs(sc.excursion_m - r["max_lat"]) <= ll_test.AGREE_TOL
    assert sc.collisions == 0
    assert sc.passed


def test_g4_catalog_cli_format_and_exit_code(monkeypatch, capsys) -> None:
    # Verify CLI --help works cleanly as a standalone script.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "metrics" / "g4_catalog.py"), "--help"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0 and "--mode" in proc.stdout

    def _fake_row(mode: str, scenario: str, seed: int, passed: bool) -> g4_catalog.CatalogRow:
        sc = ScenarioScore(scenario, "A", seed, passed, 0 if passed else 1, 0, 0, 1, 0.2, 5.0, 10.0, "")
        return g4_catalog.CatalogRow(mode, scenario, seed, sc, "ok" if passed else "fail")

    # Passing run exits 0 and prints header, rows, and summary.
    monkeypatch.setattr(g4_catalog, "run_one", lambda m, s, sd: _fake_row(m, s, sd, True))
    rc_ok = g4_catalog.main(["--mode", "lattice"])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "mode" in out_ok and "cut_in" in out_ok and "red_light" in out_ok and "lost_loc" in out_ok
    assert "summary: 9/9 passed" in out_ok

    # Any failed run exits non-zero.
    monkeypatch.setattr(
        g4_catalog, "run_one",
        lambda m, s, sd: _fake_row(m, s, sd, not (s == "red_light" and sd == 1)),
    )
    rc_bad = g4_catalog.main(["--mode", "both"])
    out_bad = capsys.readouterr().out
    assert rc_bad == 1
    assert "summary: 16/18 passed" in out_bad and "NO" in out_bad
