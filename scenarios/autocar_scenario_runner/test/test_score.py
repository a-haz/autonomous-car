"""PR-08 scorer unit tests. No ROS.

Tolerances, written before measuring:
- Lateral error and jerk from score_run on the synthetic trace below match the
  hand-computed values within HAND_TOL = 1e-9 (plain float arithmetic).
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from autocar_scenario_runner.score import (
    INJECTORS_NOTE,
    Sample,
    ScenarioScore,
    evaluate,
    load_catalog,
    long_jerk,
    score_run,
)

HAND_TOL = 1e-9
ROOT = Path(__file__).resolve().parents[3]
MAX_LAT, MAX_JERK = 0.50, 5.0


def _clean(**kw) -> ScenarioScore:
    base = dict(scenario_id="figure8", brain="A", seed=0, passed=False, collisions=0, red_light_violations=0,
                loc_lost_unheld=0, gate_holds=3, max_lat_err_m=0.2, max_long_jerk=1.0, time_s=10.0,
                disengage_reason="goal")
    base.update(kw)
    return ScenarioScore(**base)


def test_clean_run_passes():
    assert evaluate(_clean(), max_lat=MAX_LAT, max_jerk=MAX_JERK).passed
    assert evaluate(_clean(disengage_reason=""), max_lat=MAX_LAT, max_jerk=MAX_JERK).passed
    assert evaluate(_clean(max_lat_err_m=MAX_LAT, max_long_jerk=MAX_JERK), max_lat=MAX_LAT, max_jerk=MAX_JERK).passed


@pytest.mark.parametrize("bad", [
    {"collisions": 1},
    {"red_light_violations": 1},
    {"loc_lost_unheld": 1},
    {"max_lat_err_m": MAX_LAT + 0.01},
    {"max_long_jerk": MAX_JERK + 0.01},
    {"disengage_reason": "timeout"},
    {"disengage_reason": "operator"},
])
def test_each_condition_fails_alone(bad):
    assert not evaluate(_clean(**bad), max_lat=MAX_LAT, max_jerk=MAX_JERK).passed


def test_builder_matches_hand_computed_trace():
    # Straight reference path along +x, 0.5 m spacing, open. Wheelbase 2.0 m.
    path = [(0.5 * i, 0.0) for i in range(21)]
    dt = 0.1
    v = [0.0, 0.0, 0.1, 0.3, 0.5, 0.6, 0.6]
    y = [0.0, 0.1, -0.2, 0.05, 0.0, 0.0, -0.1]
    yaw = [0.0, 0.0, 0.0, 0.1, 0.0, -0.05, 0.0]
    contacts = [0, 0, 1, 0, 0, 2, 0]
    verdict = ["pass", "clip", "pass", "hold", "hold", "pass", "pass"]
    s = [Sample(k * dt, 1.0 + 0.2 * k, y[k], yaw[k], v[k], contacts[k], verdict[k]) for k in range(7)]
    sc = score_run(s, path, scenario_id="synthetic", brain="C", seed=2, wheelbase_m=2.0,
                   disengage_reason="", closed=False)
    # Hand: accel [0, 1, 2, 2, 1, 0] m/s^2, jerk [10, 10, 0, -10, -10] m/s^3.
    want_jerk = [10.0, 10.0, 0.0, -10.0, -10.0]
    got = long_jerk(s)
    assert len(got) == 5 and all(abs(g - w) <= HAND_TOL for g, w in zip(got, want_jerk))
    assert abs(sc.max_long_jerk - 10.0) <= HAND_TOL
    # Hand: rear |y| max 0.2; front |y + 2 sin(yaw)|: 0.05 + 2 sin(0.1) = 0.24966683 is the max.
    want_front = max(abs(y[k] + 2.0 * math.sin(yaw[k])) for k in range(7))
    assert abs(want_front - (0.05 + 2.0 * math.sin(0.1))) <= HAND_TOL
    assert abs(sc.max_lat_err_m - want_front) <= HAND_TOL
    assert f"max_lat_rear_m={0.2:.6f}" in sc.notes
    print(f"\nPR-08 hand trace: jerk={got} max_lat={sc.max_lat_err_m:.9f} (hand {want_front:.9f})")
    assert sc.collisions == 3 and sc.gate_holds == 2
    assert abs(sc.time_s - 0.6) <= HAND_TOL
    assert sc.red_light_violations == 0 and sc.loc_lost_unheld == 0 and INJECTORS_NOTE in sc.notes
    assert sc.passed is False  # not evaluated yet
    assert not evaluate(sc, max_lat=MAX_LAT, max_jerk=MAX_JERK).passed  # 3 collisions, 10 m/s^3


def test_builder_needs_three_samples():
    with pytest.raises(ValueError, match="at least 3 samples"):
        score_run([Sample(0, 0, 0, 0, 0)] * 2, [(0, 0), (1, 0)], scenario_id="x", brain="A", seed=0,
                  wheelbase_m=2.0, disengage_reason="")


def test_catalog_loader():
    cat = load_catalog(ROOT / "scenarios" / "catalog.yaml")
    print(f"\nPR-08 catalog: site={cat.site} seeds={cat.seeds} ids={cat.scenario_ids}")
    assert cat.scenario_ids == ("cut_in", "red_light", "lost_loc")
    assert cat.seeds == (0, 1, 2)
    assert cat.site == "figure8_v0"


def test_catalog_loader_rejects_missing_parts(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("site: x\nscenarios:\n  - id: a\n")
    with pytest.raises(ValueError, match="needs seeds"):
        load_catalog(p)
