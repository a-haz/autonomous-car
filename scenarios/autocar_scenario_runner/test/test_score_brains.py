"""PR-08 integrated check: Brain A and Brain C through the same scorer.

Brain A: the existing G1 figure-8 run (test_g1_closed_loop._run, roadside
boxes, three G1 seeds), unchanged. Its BicycleBackend is swapped for a
subclass that only records the state after every step (and the start state),
plus the per-tick contacts with the same G1 collision check. The recorded run
goes through score_run against the centerline, starting at the G1 start
index, with disengage_reason "goal" when the lap completed.

Brain C: the existing stub straight run (test_alpamayo_gate_run.run_straight,
15 s through the command gate), recorded the same way plus every gate
verdict, scored against the straight line it starts on, disengage_reason ""
(the run ends at its time limit with no disengage).

Both are evaluated with the G1 bar max_lat = 0.50 m and max_jerk = the gate's
jerk clamp GateParams().jerk_max + JERK_FD_TOL, where JERK_FD_TOL = 1e-6
covers finite-difference roundoff.

Pass rule, written before measuring:
- Brain A, each seed: the score agrees with the G1 run itself, max rear and
  front lateral error each within AGREE_TOL = 1e-9 m of G1's max_rear and
  max_front (score max_lat = their max), collisions equal, time within 1e-9 s;
  and evaluate passes.
- Brain C: gate_holds 0, the score's collisions 0, time 15 s within 1e-9,
  and evaluate passes.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from autocar_command_gate.gate import CommandGate, GateParams
from autocar_ctrl.bicycle import L_TWIN
from autocar_scenario_runner.score import Sample, evaluate, score_run
from autocar_vehicle_interface.bicycle import BicycleBackend

ROOT = Path(__file__).resolve().parents[3]
for d in ("brains/modular/autocar_plan/test", "brains/e2e/autocar_alpamayo_stub/test"):
    sys.path.insert(0, str(ROOT / d))
import test_alpamayo_gate_run as crun  # noqa: E402
import test_g1_closed_loop as g1  # noqa: E402

MAX_LAT = g1.LAT_ERR_BAR_M
JERK_FD_TOL = 1e-6
MAX_JERK = GateParams().jerk_max + JERK_FD_TOL
AGREE_TOL = 1e-9


class _Recorder:
    def __init__(self, dt: float, obj_polys=()) -> None:
        self.dt, self.obj_polys, self.samples, self.verdicts, self.t = dt, list(obj_polys), [], [], 0.0

    def backend_cls(self):
        rec = self

        class RecordingBackend(BicycleBackend):
            def __init__(self, *a, **kw) -> None:
                super().__init__(*a, **kw)
                rec._add(self.state)

            def step(self, dt: float):
                st = super().step(dt)
                rec.t += dt
                rec._add(st)
                return st

        return RecordingBackend

    def gate_cls(self):
        rec = self

        class RecordingGate(CommandGate):
            def tick(self, *a, **kw):
                out = super().tick(*a, **kw)
                rec.verdicts.append(out.verdict)
                return out

        return RecordingGate

    def _add(self, st) -> None:
        car = g1._car_poly(st)
        contacts = sum(g1._overlap(car, op) for op in self.obj_polys)
        self.samples.append(Sample(self.t, st.x, st.y, st.yaw, st.v, contacts))

    def with_verdicts(self) -> list[Sample]:
        # sample k+1 is the state after the tick whose gate verdict is verdicts[k]
        assert len(self.verdicts) == len(self.samples) - 1
        out = [self.samples[0]]
        for s, vd in zip(self.samples[1:], self.verdicts):
            out.append(Sample(s.t, s.x, s.y, s.yaw, s.v, s.contacts, vd))
        return out


@pytest.mark.parametrize("seed,frac_off", list(enumerate(g1.SEEDS)))
def test_brain_a_g1_scores_agree(seed, frac_off, monkeypatch):
    frac, off = frac_off
    lane = g1._lane()
    objects = g1._roadside_objects(lane)
    rec = _Recorder(g1.DT_CTRL, [g1._obj_poly(o) for o in objects])
    monkeypatch.setattr(g1, "BicycleBackend", rec.backend_cls())
    r = g1._run(frac, off, objects)
    i0, _ = g1._start(lane, frac, off)
    sc = score_run(rec.samples, [tuple(p) for p in lane], scenario_id="g1_figure8", brain="A", seed=seed,
                   wheelbase_m=L_TWIN, disengage_reason="goal" if r["traveled"] >= r["lap_m"] else "timeout",
                   closed=True, start_idx=i0)
    evaluate(sc, max_lat=MAX_LAT, max_jerk=MAX_JERK)
    rear = float(next(n for n in sc.notes if n.startswith("max_lat_rear_m=")).split("=")[1])
    front = float(next(n for n in sc.notes if n.startswith("max_lat_front_m=")).split("=")[1])
    print(f"\nPR-08 score A seed={seed} start={frac:.3f} off={off:+.2f}: passed={sc.passed} max_lat={sc.max_lat_err_m:.4f} "
          f"(rear {rear:.4f} front {front:.4f}; G1 run rear {r['max_rear']:.4f} front {r['max_front']:.4f}) "
          f"jerk={sc.max_long_jerk:.4f} collisions={sc.collisions} (G1 {r['collisions']}) holds={sc.gate_holds} "
          f"t={sc.time_s:.2f} s (G1 {r['t']:.2f}) reason={sc.disengage_reason!r}")
    assert abs(sc.max_lat_err_m - max(r["max_rear"], r["max_front"])) <= AGREE_TOL
    assert abs(rear - r["max_rear"]) <= 1e-6 and abs(front - r["max_front"]) <= 1e-6  # notes carry 6 decimals
    assert sc.collisions == r["collisions"]
    assert abs(sc.time_s - r["t"]) <= AGREE_TOL
    assert sc.passed


def test_brain_c_stub_straight_run_scores(monkeypatch):
    rec = _Recorder(crun.DT_CTRL)
    monkeypatch.setattr(crun, "BicycleBackend", rec.backend_cls())
    monkeypatch.setattr(crun, "CommandGate", rec.gate_cls())
    r = crun.run_straight()
    samples = rec.with_verdicts()
    line = [(float(x), 0.0) for x in range(0, 101)]
    sc = score_run(samples, line, scenario_id="c_stub_straight", brain="C", seed=0, wheelbase_m=L_TWIN,
                   disengage_reason="", closed=False, start_idx=0)
    evaluate(sc, max_lat=MAX_LAT, max_jerk=MAX_JERK)
    print(f"\nPR-08 score C stub straight: passed={sc.passed} max_lat={sc.max_lat_err_m:.4f} jerk={sc.max_long_jerk:.4f} "
          f"collisions={sc.collisions} holds={sc.gate_holds} verdicts={r['verdicts']} t={sc.time_s:.2f} s "
          f"reason={sc.disengage_reason!r}")
    assert sc.gate_holds == 0 and sc.collisions == 0
    assert abs(sc.time_s - crun.RUN_S) <= AGREE_TOL
    assert sc.passed
