"""PR-10 integrated check: Brain C stub through the command gate on the bicycle twin.

A short straight run, no Brain A in the loop. The car starts at rest at
(0, 0, yaw 0). Every 0.1 s the adapter (stub backend, all four cameras
present) is called with the last 16 poses at 10 Hz (padded with the start
pose) and a commanded speed of V_CMD = 5.0 m/s, which the stub caps at
4.0 m/s. The trajectory goes to map rows with the localization pose (GT/INS
stub), the shared StanleyPID turns it into steer and accel at 50 Hz exactly
as in the G1 loop, and the existing CommandGate (default GateParams,
supervisor RUNNING, no lead, no occupancy) ticks every command before the
twin applies it. RUN_S = 15 s.

Pass rule, written before measuring:
- the gate never holds: every verdict is pass or clip (rate/jerk limits only);
- no trajectory is degraded and every one has 64 points;
- the run stays straight: max |y| <= 1e-6 m and max |yaw| <= 1e-6 rad;
- speed: max v <= 4.0 + 0.5 m/s, and over the last 5 s |v - 4.0| <= 0.25 m/s.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from autocar_alpamayo_stub.stub import CAMERAS, AlpamayoAdapter, rows
from autocar_command_gate.gate import Cmd, CommandGate, GateParams
from autocar_ctrl.bicycle import L_TWIN, BicycleParams, BicycleState
from autocar_ctrl.stanley import StanleyPID
from autocar_loc.gt_ins import GtInsStub, Localization
from autocar_plan.simple_planner import closest_frenet
from autocar_vehicle_interface.bicycle import BicycleBackend

DT_CTRL = 0.02
PLAN_EVERY = 5
V_CMD = 5.0
V_STUB = 4.0
RUN_S = 15.0


def run_straight() -> dict:
    backend = BicycleBackend(BicycleState(0.0, 0.0, 0.0, 0.0), BicycleParams())

    def gt():
        s = backend.state
        return (s.x, s.y, s.yaw, s.v)

    loc = Localization(GtInsStub(gt))
    adapter = AlpamayoAdapter("stub")
    ctrl = StanleyPID(L_TWIN)
    gate = CommandGate(GateParams())
    empty = np.zeros((0, 2), dtype=np.float32)
    cams = {k: b"\x00\x10\x20" for k in CAMERAS}
    hist = deque([(0.0, 0.0, 0.0)] * 16, maxlen=16)
    verdicts: dict[str, int] = {}
    t, seq, n_plan, n_degraded, bad_len = 0.0, 0, 0, 0, 0
    max_y = max_yaw = max_v = 0.0
    tail_v: list[float] = []
    traj = None
    for k in range(int(round(RUN_S / DT_CTRL))):
        st = backend.state
        pose = loc.step(int(round(t * 1e9)))
        if k % PLAN_EVERY == 0:
            hist.append((pose.x, pose.y, pose.theta))
            out = adapter.infer(cams, list(hist), V_CMD, t)
            n_plan += 1
            n_degraded += out["degraded"]
            bad_len += len(out["points"]) != 64
            traj = np.array(rows(out, (pose.x, pose.y, pose.theta)))
        fx, fy = pose.x + L_TWIN * math.cos(pose.theta), pose.y + L_TWIN * math.sin(pose.theta)
        e, th, vref, _ = closest_frenet((fx, fy, pose.theta), traj)
        cmd = Cmd(t, ctrl.lateral(e, th, st.v), ctrl.longitudinal(st.v, vref, DT_CTRL), False, seq, "C")
        seq += 1
        g = gate.tick(t, cmd, "RUNNING", None, empty, (st.x, st.y, st.yaw), st.v, False)
        verdicts[g.verdict] = verdicts.get(g.verdict, 0) + 1
        backend.set_command(g.cmd.steer, g.cmd.accel)
        st = backend.step(DT_CTRL)
        t += DT_CTRL
        max_y, max_yaw, max_v = max(max_y, abs(st.y)), max(max_yaw, abs(st.yaw)), max(max_v, st.v)
        if t > RUN_S - 5.0 + 1e-9:
            tail_v.append(st.v)
    return {"verdicts": verdicts, "n_plan": n_plan, "n_degraded": n_degraded, "bad_len": bad_len,
            "max_y": max_y, "max_yaw": max_yaw, "max_v": max_v, "x": backend.state.x,
            "tail_err": max(abs(v - V_STUB) for v in tail_v), "v_end": backend.state.v}


def test_stub_trajectory_passes_gate_on_straight_run():
    r = run_straight()
    print(f"\nC gate run {RUN_S:.0f} s: verdicts={r['verdicts']} plans={r['n_plan']} degraded={r['n_degraded']} "
          f"max|y|={r['max_y']:.2e} m max|yaw|={r['max_yaw']:.2e} rad max v={r['max_v']:.4f} "
          f"last 5 s max|v-4|={r['tail_err']:.4f} v_end={r['v_end']:.4f} x_end={r['x']:.2f} m")
    assert set(r["verdicts"]) <= {"pass", "clip"}
    assert r["n_degraded"] == 0 and r["bad_len"] == 0
    assert r["max_y"] <= 1e-6 and r["max_yaw"] <= 1e-6
    assert r["max_v"] <= V_STUB + 0.5
    assert r["tail_err"] <= 0.25
