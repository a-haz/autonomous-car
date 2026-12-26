"""Host contract tests for Brain C AdapterNode under the rclpy stand-in in tests/conftest.py."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from autocar_alpamayo_stub.stub import CAMERAS, HIST_N, N, AlpamayoAdapter
from tests.conftest import ros  # noqa: F401

MOD = ("autocar_alpamayo_adapter.adapter_node", "AdapterNode")
SETUP = Path(__file__).resolve().parents[1] / "setup.py"


def _pose(ros, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
    return ros.Msg(pose=ros.Msg(pose=ros.Msg(
        position=ros.Msg(x=x, y=y, z=0.0),
        orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw)),
    )))


def _feed_cams(ros, node, t: float, cams=CAMERAS, payload: bytes = b"\x01\x02\x03\x04") -> None:
    node.now_ns = round(t * 1e9)
    for cam in cams:
        ros.deliver(node, f"/sensors/camera/{cam}/image", ros.Msg(data=payload))


def _feed_pose_state(ros, node, t: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, v: float = 3.0) -> None:
    node.now_ns = round(t * 1e9)
    ros.deliver(node, "/localization/pose", _pose(ros, x, y, yaw))
    ros.deliver(node, "/vehicle/state", ros.Msg(v_mps=v))


def _warmup(ros, node, t0: float = 1.0, count: int = HIST_N, v: float = 3.0) -> float:
    t = t0
    for k in range(count):
        t = t0 + 0.1 * k
        _feed_pose_state(ros, node, t, x=0.3 * k, y=0.0, yaw=0.0, v=v)
    return t


def _health(node):
    return node.sent["/brains/c/health"][-1]


def test_warmup_under_16_history_is_degraded_with_no_trajectory(ros) -> None:
    node = ros.make(*MOD)
    t = _warmup(ros, node, t0=1.0, count=HIST_N - 1)
    _feed_cams(ros, node, t)
    ros.spin_once(node, t)
    assert node.sent["/brains/c/trajectory"] == []
    h = _health(node)
    assert h.brain == "C" and h.ok is False and h.degraded is True
    assert h.note == f"warming_up:{HIST_N - 1}/{HIST_N}"


def test_nominal_4cam_16hist_publishes_trajectory_and_healthy_status(ros) -> None:
    node = ros.make(*MOD)
    t = _warmup(ros, node, t0=1.0, count=HIST_N, v=3.0)
    _feed_cams(ros, node, t)
    ros.spin_once(node, t)

    traj = node.sent["/brains/c/trajectory"][-1]
    assert traj.header.frame_id == "base_link"
    assert traj.source == "C"
    assert len(traj.points) == N
    assert traj.reasoning == "stub:hold_heading"

    ref = AlpamayoAdapter("stub").infer({c: b"\x01\x02\x03\x04" for c in CAMERAS}, list(node._hist), 3.0, t)
    for pt, r in zip(traj.points, ref["points"]):
        assert math.isclose(pt.t, r["t"], abs_tol=1e-12)
        assert math.isclose(pt.x_ego, r["x_ego"], abs_tol=1e-12)
        assert math.isclose(pt.y_ego, r["y_ego"], abs_tol=1e-12)
        assert math.isclose(pt.v, r["v"], abs_tol=1e-12)
        assert math.isclose(pt.a, r["a"], abs_tol=1e-12)
        assert math.isclose(pt.kappa, r["kappa"], abs_tol=1e-12)

    h = _health(node)
    assert h.brain == "C" and h.ok is True and h.degraded is False
    assert math.isclose(h.last_ok_stamp, t)


def test_missing_or_stale_camera_falls_back_to_black_frame_and_degraded_health(ros) -> None:
    node = ros.make(*MOD)
    t = _warmup(ros, node, t0=1.0, count=HIST_N)
    # Only 3 of 4 cameras arrive ("sr" missing).
    _feed_cams(ros, node, t, cams=("wide", "long", "sl"))
    ros.spin_once(node, t)
    assert len(node.sent["/brains/c/trajectory"][-1].points) == N
    h_miss = _health(node)
    assert h_miss.ok is True and h_miss.degraded is True
    assert "sr" in h_miss.note

    # All 4 cameras arrive at t, then after cam_stale_s (0.5 s) only 3 refresh.
    _feed_cams(ros, node, t, cams=CAMERAS)
    t2 = t + 0.6
    _feed_pose_state(ros, node, t2, x=5.0, y=0.0, yaw=0.0, v=3.0)
    _feed_cams(ros, node, t2, cams=("wide", "long", "sr"))  # "sl" is now stale
    ros.spin_once(node, t2)
    h_stale = _health(node)
    assert h_stale.ok is True and h_stale.degraded is True
    assert "sl" in h_stale.note


@pytest.mark.parametrize("case", ("missing", "stale_pose", "stale_state"))
def test_missing_or_stale_pose_or_state_is_degraded_without_trajectory(ros, case: str) -> None:
    node = ros.make(*MOD)
    if case == "missing":
        ros.spin_once(node, 1.0)
        assert node.sent["/brains/c/trajectory"] == []
    else:
        t = _warmup(ros, node, t0=1.0, count=HIST_N)
        _feed_cams(ros, node, t)
        ros.spin_once(node, t)
        assert len(node.sent["/brains/c/trajectory"]) == 1
        t2 = t + 0.2  # past stale_s = 0.08 s
        node.now_ns = round(t2 * 1e9)
        if case == "stale_pose":
            ros.deliver(node, "/vehicle/state", ros.Msg(v_mps=3.0))
        else:
            ros.deliver(node, "/localization/pose", _pose(ros, 5.0, 0.0, 0.0))
        ros.spin_once(node, t2)
        assert len(node.sent["/brains/c/trajectory"]) == 1

    h = _health(node)
    assert h.ok is False and h.degraded is True


def test_backward_clock_jump_resets_history_and_recovers(ros) -> None:
    node = ros.make(*MOD)
    t = _warmup(ros, node, t0=5.0, count=HIST_N)
    _feed_cams(ros, node, t)
    ros.spin_once(node, t)
    assert _health(node).ok is True and _health(node).degraded is False
    n_pub = len(node.sent["/brains/c/trajectory"])

    ros.rewind(node, 1.0)
    assert len(node._hist) == 0
    ros.spin_once(node, 1.0)
    assert _health(node).ok is False and _health(node).degraded is True
    assert len(node.sent["/brains/c/trajectory"]) == n_pub

    # One fresh pose is not enough; needs full 16-sample warmup again.
    _feed_pose_state(ros, node, 1.1)
    _feed_cams(ros, node, 1.1)
    ros.spin_once(node, 1.1)
    assert _health(node).ok is False and _health(node).degraded is True
    assert len(node.sent["/brains/c/trajectory"]) == n_pub

    # Remaining 15 samples restore healthy publication.
    t_rec = _warmup(ros, node, t0=1.2, count=HIST_N - 1)
    _feed_cams(ros, node, t_rec)
    ros.spin_once(node, t_rec)
    assert _health(node).ok is True and _health(node).degraded is False
    assert len(node.sent["/brains/c/trajectory"]) == n_pub + 1


def test_invalid_backend_raises_value_error(ros) -> None:
    with pytest.raises(ValueError):
        ros.make(*MOD, backend="unknown_backend")


def test_reasoning_truncated_to_4kb_utf8_safe(ros, monkeypatch) -> None:
    node = ros.make(*MOD)
    t = _warmup(ros, node, t0=1.0, count=HIST_N)
    _feed_cams(ros, node, t)
    real_infer = node._adapter.infer

    # 3-byte UTF-8 character repeated 2000 times = 6000 bytes (> 4096).
    long_reason = "\u3042" * 2000

    def _infer_long(*a, **kw):
        out = real_infer(*a, **kw)
        out["reasoning"] = long_reason
        return out

    monkeypatch.setattr(node._adapter, "infer", _infer_long)
    ros.spin_once(node, t)
    reason = node.sent["/brains/c/trajectory"][-1].reasoning
    encoded = reason.encode("utf-8")
    assert len(encoded) <= 4096
    assert len(encoded) == 4095  # 1365 * 3 bytes, no split multi-byte char
    assert reason == "\u3042" * 1365


def test_entry_point_registered_and_never_publishes_vehicle_command(ros) -> None:
    tree = ast.parse(SETUP.read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "setup")
    eps = next(kw.value for kw in call.keywords if kw.arg == "entry_points")
    assert "adapter_node = autocar_alpamayo_adapter.adapter_node:main" in ast.literal_eval(eps)["console_scripts"]

    node = ros.make(*MOD)
    t = _warmup(ros, node, t0=1.0, count=HIST_N)
    _feed_cams(ros, node, t)
    ros.spin_once(node, t)
    assert "/vehicle/command" not in node.sent
    assert "/brains/c/command" not in node.sent
