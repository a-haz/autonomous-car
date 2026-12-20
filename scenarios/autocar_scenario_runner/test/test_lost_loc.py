"""PR-08 lost_loc scenario: injected on the bicycle loop and scored by the shared scorer.

The loop is test_g2_loc_drop._run, unchanged (GT/INS stub, centerline
planner, StanleyPID, command gate with the supervisor, bicycle twin, GNSS
muted by inject_loc_drop at T_DROP = 10 s, run to 16 s). Recording hooks
only: its Localization is swapped for a subclass that records, after each
step, the true state from the stub's ground truth and loc.healthy (the value
the loop feeds the supervisor), and its CommandGate for a subclass that
records each verdict. The supervisor state per tick is the loop's own
record. duration_s and the seeds come from scenarios/catalog.yaml.

Pass rule, written before measuring:
- Synthetic trace: loc_lost_unheld counts exactly the ticks with loc bad
  and supervisor RUNNING (held ticks do not count).
- Brain A, each catalog seed: score_lost_loc passes with max_lat = the
  catalog's 1.0 m lost_loc bar and max_jerk = GateParams().jerk_max +
  JERK_FD_TOL (1e-6, finite-difference roundoff); loc_lost_unheld == 0; the
  supervisor is DEGRADED or HOLD at some tick after the injection and only
  RUNNING, DEGRADED or HOLD appear; excursion < 1.0 m; collisions 0; and the
  excursion equals the loop's own max_lat (the G2 loc_drop number) within
  AGREE_TOL = 1e-9 m.
- Negative: with the supervisor fed loc = healthy regardless (the loop's
  _health patched), the same seed-0 run has loc_lost_unheld > 0, only
  RUNNING after the injection, and fails.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from autocar_command_gate.gate import CommandGate, GateParams
from autocar_ctrl.bicycle import L_TWIN
from autocar_loc.gt_ins import Localization
from autocar_plan import make_planner
from autocar_scenario_runner.lost_loc import EXCURSION_BAR_M, score_lost_loc, spec_from_catalog
from autocar_scenario_runner.score import INJECTORS_NOTE, Sample, load_catalog, score_run

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "brains" / "modular" / "autocar_plan" / "test"))
import test_g1_closed_loop as g1  # noqa: E402
import test_g2_loc_drop as g2  # noqa: E402

CATALOG = ROOT / "scenarios" / "catalog.yaml"
JERK_FD_TOL = 1e-6
MAX_JERK = GateParams().jerk_max + JERK_FD_TOL
AGREE_TOL = 1e-9


def test_catalog_params_and_spec():
    spec = spec_from_catalog(CATALOG)
    assert spec.duration_s == 2.0 and spec.seeds == (0, 1, 2) and spec.inject == "/scenario/inject/loc_drop"
    cat = load_catalog(CATALOG)
    assert cat.params["cut_in"] == {"lead_dx": 12.0, "v_rel": -2.0, "lane_offset": 3.5}
    assert cat.params["red_light"] == {"t_to_line_s": 2.0}


def test_loc_lost_unheld_counts_synthetic_trace():
    path = [(float(i), 0.0) for i in range(20)]
    #           0          1          2           3           4           5           6          7
    states = ["RUNNING", "RUNNING", "RUNNING", "DEGRADED", "DEGRADED", "HOLD", "RUNNING", "RUNNING"]
    loc_ok = [True, False, False, False, True, False, True, False]
    s = [Sample(0.1 * k, 1.0 + 0.5 * k, 0.0, 0.0, 5.0, sup_state=states[k], loc_ok=loc_ok[k]) for k in range(8)]
    sc = score_run(s, path, scenario_id="t", brain="A", seed=0, wheelbase_m=2.0, disengage_reason="", closed=False)
    assert sc.loc_lost_unheld == 3  # ticks 1, 2, 7; ticks 3 and 5 are held
    held = [Sample(x.t, x.x, x.y, x.yaw, x.v, sup_state="DEGRADED" if not x.loc_ok else x.sup_state, loc_ok=x.loc_ok)
            for x in s]
    assert score_run(held, path, scenario_id="t", brain="A", seed=0, wheelbase_m=2.0, disengage_reason="",
                     closed=False).loc_lost_unheld == 0
    assert INJECTORS_NOTE in sc.notes and "cut_in" in INJECTORS_NOTE and "loc" not in INJECTORS_NOTE


def run_lost_loc(seed: int, *, ignore_loc: bool = False, planner_mode: str = "centerline"):
    spec = spec_from_catalog(CATALOG)
    frac, off = g1.SEEDS[seed]
    ticks, verdicts = [], []

    class RecLoc(Localization):
        def step(self, stamp_ns):
            pose = super().step(stamp_ns)
            x, y, yaw, v = self.backend.gt()
            ticks.append((stamp_ns * 1e-9, x, y, yaw, v, bool(self.healthy)))
            return pose

    class RecGate(CommandGate):
        def tick(self, *a, **kw):
            out = super().tick(*a, **kw)
            verdicts.append(out.verdict)
            return out

    orig_loc, orig_gate, orig_health, orig_planner = g2.Localization, g2.CommandGate, g2._health, g2.CenterlinePlanner
    try:
        g2.Localization = RecLoc
        g2.CommandGate = RecGate
        if ignore_loc:
            g2._health = lambda loc_ok: orig_health(True)
        if planner_mode != "centerline":
            g2.CenterlinePlanner = lambda *a, **kw: make_planner(planner_mode, *a, **kw)
        r = g2._run(frac, off, spec.duration_s)
    finally:
        g2.Localization = orig_loc
        g2.CommandGate = orig_gate
        g2._health = orig_health
        g2.CenterlinePlanner = orig_planner
    states = r["rec"]["state"]
    assert len(ticks) == len(states) == len(verdicts)
    lane = g1._lane()
    polys = [g1._obj_poly(o) for o in g1._roadside_objects(lane)]
    samples = []
    for (t, x, y, yaw, v, ok), st, vd in zip(ticks, states, verdicts):
        car = g1._car_poly(SimpleNamespace(x=x, y=y, yaw=yaw))
        samples.append(Sample(t, x, y, yaw, v, sum(g1._overlap(car, p) for p in polys), vd, st.name, ok))
    i0, _ = g1._start(lane, frac, off)
    sc = score_lost_loc(samples, [tuple(p) for p in lane], brain="A", seed=seed, wheelbase_m=L_TWIN,
                        t_inject_s=g2.T_DROP, start_idx=i0, max_lat=EXCURSION_BAR_M, max_jerk=MAX_JERK)
    return sc, r, samples


def _run_scored(seed: int, monkeypatch=None, ignore_loc: bool = False, planner_mode: str = "centerline"):
    return run_lost_loc(seed, ignore_loc=ignore_loc, planner_mode=planner_mode)


def _line(tag, sc, r):
    notes = dict(n.split("=", 1) for n in sc.notes if "=" in n)
    return (f"\nPR-08 lost_loc {tag} seed={sc.seed}: passed={sc.passed} loc_lost_unheld={sc.loc_lost_unheld} "
            f"states_after_inject={notes['states_after_inject']} held_s={notes['held_s_after_inject']} "
            f"excursion={sc.excursion_m:.4f} m (G2 loop max_lat {r['max_lat']:.4f}) max_lat={sc.max_lat_err_m:.4f} "
            f"jerk={sc.max_long_jerk:.4f} collisions={sc.collisions} gate_holds={sc.gate_holds} t={sc.time_s:.2f} s")


@pytest.mark.parametrize("seed", spec_from_catalog(CATALOG).seeds)
def test_lost_loc_brain_a_passes(seed, monkeypatch):
    sc, r, _ = _run_scored(seed, monkeypatch)
    print(_line("A", sc, r))
    notes = dict(n.split("=", 1) for n in sc.notes if "=" in n)
    states = set(notes["states_after_inject"].split(","))
    assert sc.loc_lost_unheld == 0
    assert states & {"DEGRADED", "HOLD"} and states <= {"RUNNING", "DEGRADED", "HOLD"}
    assert sc.excursion_m < EXCURSION_BAR_M
    assert abs(sc.excursion_m - r["max_lat"]) <= AGREE_TOL
    assert sc.collisions == 0
    assert sc.passed


def test_lost_loc_negative_supervisor_ignores_loc(monkeypatch):
    sc, r, samples = _run_scored(0, monkeypatch, ignore_loc=True)
    print(_line("negative (supervisor ignores loc)", sc, r))
    assert {s.sup_state for s in samples if s.t >= g2.T_DROP - 1e-9} == {"RUNNING"}
    assert sc.loc_lost_unheld > 0
    assert not sc.passed
