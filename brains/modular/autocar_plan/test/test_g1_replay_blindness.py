"""PR-07a blindness: the planner cannot tell gt from a replay of the same dicts.

The existing G1 static-obstacle run (test_g1_closed_loop: one 1 m static
box on the centerline 40 m along the lap, start at the lap start, no
offset) is run with perc_source=gt and every TrackedObjects dict the
planner receives is recorded and written to a JSON file. The same run is
then repeated with a replay backend (this test only, not a perc_source
value) that reads that file and serves the dicts back in order through
TrackedObjects, the same ABI the gt backend uses.

Rule, written before running: both runs have the same number of planner
steps (more than zero), at every step the dict the planner gets and the
pose it gets are equal and the 64 x 5 trajectory it returns is identical
element for element, and the two runs end with the same result (stop
command time, final state, collisions, clearance, lateral errors).
"""
from __future__ import annotations

import json
import math

import numpy as np
from autocar_perc.source import Perception
from autocar_perc.tracked import TrackedObjects
from autocar_perc_gt.stub import CLASS_STATIC, GtObj

import test_g1_closed_loop as g1

_PLANNER = g1.CenterlinePlanner  # the real planner, captured before any patching


class _RecordingPerception(Perception):
    def __init__(self, log: list[dict], *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.log = log

    def msg(self) -> dict:
        m = super().msg()
        self.log.append(json.loads(json.dumps(m)))
        return m


class _ReplayBackend:
    """Serves recorded TrackedObjects dicts back in order, checking the stamp."""

    def __init__(self, msgs: list[dict]) -> None:
        self.msgs = list(msgs)
        self.i = 0

    def detect(self, stamp_ns: int) -> TrackedObjects:
        m = self.msgs[self.i]
        self.i += 1
        assert m["stamp_ns"] == stamp_ns
        return TrackedObjects.from_msg(m)


class _ReplayPerception:
    def __init__(self, backend: _ReplayBackend) -> None:
        self.backend = backend
        self.tracked: TrackedObjects | None = None

    def step(self, stamp_ns: int) -> TrackedObjects:
        self.tracked = self.backend.detect(stamp_ns)
        return self.tracked

    def msg(self) -> dict:
        return self.tracked.to_msg()


def _recording_planner(calls: list[tuple]):
    class _P(_PLANNER):
        def step(self, pose, tracked, lights):
            traj = super().step(pose, tracked, lights)
            calls.append((tuple(pose), json.loads(json.dumps(tracked)), traj.copy()))
            return traj
    return _P


def _obstacle() -> GtObj:
    lane = g1._lane()
    i = int(round(40.0 / 0.25))
    a, b = lane[i], lane[i + 1]
    return GtObj(200, CLASS_STATIC, a[0], a[1], math.atan2(b[1] - a[1], b[0] - a[0]), 1.0, 1.0, 1.0)


def _summary(r: dict) -> tuple:
    st = r["state"]
    return (r["t_stop_cmd"], r["t"], r["v"], st.x, st.y, st.yaw, r["collisions"], r["min_clear"],
            r["max_rear"], r["rms_rear"], r["max_front"], r["rms_front"], r["traveled"])


def test_planner_commands_identical_from_gt_and_replay(monkeypatch, tmp_path):
    obj = _obstacle()
    recorded: list[dict] = []
    gt_calls: list[tuple] = []
    monkeypatch.setattr(g1, "Perception", lambda src, objs: _RecordingPerception(recorded, src, objs))
    monkeypatch.setattr(g1, "CenterlinePlanner", _recording_planner(gt_calls))
    r_gt = g1._run(0.0, 0.0, [obj], t_max=60.0)

    path = tmp_path / "tracked_objects.json"
    path.write_text(json.dumps(recorded))
    backend = _ReplayBackend(json.loads(path.read_text()))
    replay_calls: list[tuple] = []
    monkeypatch.setattr(g1, "Perception", lambda src, objs: _ReplayPerception(backend))
    monkeypatch.setattr(g1, "CenterlinePlanner", _recording_planner(replay_calls))
    r_replay = g1._run(0.0, 0.0, [obj], t_max=60.0)

    print(f"\nreplay blindness: planner steps gt={len(gt_calls)} replay={len(replay_calls)}  "
          f"recorded dicts={len(recorded)} ({path.stat().st_size} bytes)  stop_cmd_t={r_gt['t_stop_cmd']}")
    assert len(gt_calls) == len(replay_calls) == len(recorded) > 0
    assert backend.i == len(recorded)
    for (pa, ta, ja), (pb, tb, jb) in zip(gt_calls, replay_calls):
        assert pa == pb
        assert ta == tb
        assert ja.shape == jb.shape and np.array_equal(ja, jb)
    assert _summary(r_gt) == _summary(r_replay)
    assert r_gt["t_stop_cmd"] is not None and r_gt["collisions"] == 0
