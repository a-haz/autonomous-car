"""Host contract tests for the Brain B AdapterNode under the rclpy stand-in in tests/conftest.py."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from autocar_autoware_adapter.convert import N, autoware_to_autocar, control_msg_to_command
from aw_mock import control, point
from tests.conftest import ros  # noqa: F401

MOD = ("autocar_autoware_adapter.adapter_node", "AdapterNode")
SETUP = Path(__file__).resolve().parents[1] / "setup.py"
AW_TRAJ = "/planning/scenario_planning/trajectory"
AW_CTRL = "/control/command/control_cmd"


def _aw_traj(ros, t: float, horizon: float = 6.3, n: int = 64):
    pts = [point(horizon * k / max(n - 1, 1), 0.5 * k, 0.0, 0.0, 5.0) for k in range(n)] if n else []
    return ros.Msg(header=ros.Msg(stamp=ros.stamp(t)), points=pts)


def _pose(ros, x: float = 0.0, y: float = 0.0, yaw: float = 0.0):
    return ros.Msg(pose=ros.Msg(pose=ros.Msg(
        position=ros.Msg(x=x, y=y, z=0.0),
        orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw)),
    )))


def _feed_traj(ros, node, t: float, *, traj=True, pose=True, horizon: float = 6.3, n: int = 64) -> None:
    node.now_ns = round(t * 1e9)
    if traj:
        msg = traj if not isinstance(traj, bool) else _aw_traj(ros, t, horizon, n)
        ros.deliver(node, AW_TRAJ, msg)
    if pose:
        ros.deliver(node, "/localization/pose", _pose(ros, 0.0, 0.2, 0.0))


def _health(node):
    return node.sent["/brains/b/health"][-1]


def test_traj_mode_nominal_matches_converter(ros) -> None:
    node = ros.make(*MOD)
    assert node._mode == "traj"
    _feed_traj(ros, node, 1.0)
    ros.spin_once(node, 1.0)
    traj = node.sent["/brains/b/trajectory"][-1]
    assert traj.source == "B" and traj.header.frame_id == "map"
    assert len(traj.points) == N
    ref = autoware_to_autocar(_aw_traj(ros, 1.0).points, 1.0, (0.0, 0.2, 0.0))
    for pt, r in zip(traj.points, ref["points"]):
        assert math.isclose(pt.t, r["t"], abs_tol=1e-12)
        assert math.isclose(pt.pose_map.position.x, r["x_map"], abs_tol=1e-12)
        assert math.isclose(pt.y_ego, r["y_ego"], abs_tol=1e-12)
        assert math.isclose(pt.v, r["v"], abs_tol=1e-12)
    assert math.isclose(traj.points[0].y_ego, -0.2, abs_tol=1e-9)
    h = _health(node)
    assert h.brain == "B" and h.ok is True and h.degraded is False


def test_traj_mode_short_horizon_is_degraded_but_published(ros) -> None:
    node = ros.make(*MOD)
    _feed_traj(ros, node, 1.0, horizon=1.5)
    ros.spin_once(node, 1.0)
    assert len(node.sent["/brains/b/trajectory"][-1].points) == N
    h = _health(node)
    assert h.degraded is True and h.note == "short_horizon"


@pytest.mark.parametrize("n", (0, 1))
def test_traj_mode_under_two_points_degraded_without_crash(ros, n: int) -> None:
    node = ros.make(*MOD)
    _feed_traj(ros, node, 1.0, n=n)
    ros.spin_once(node, 1.0)
    assert node.sent.get("/brains/b/trajectory", []) == []
    h = _health(node)
    assert h.ok is False and h.degraded is True and h.note.startswith("invalid_trajectory")


@pytest.mark.parametrize("case", ("missing", "no_pose", "stale_pose", "stale_traj"))
def test_traj_mode_missing_or_stale_inputs_degraded(ros, case: str) -> None:
    node = ros.make(*MOD)
    if case == "missing":
        ros.spin_once(node, 1.0)
    elif case == "no_pose":
        _feed_traj(ros, node, 1.0, pose=False)
        ros.spin_once(node, 1.0)
    elif case == "stale_pose":
        _feed_traj(ros, node, 1.0)
        ros.spin_once(node, 1.0)
        assert _health(node).degraded is False
        _feed_traj(ros, node, 1.2, pose=False)
        ros.spin_once(node, 1.2)
    else:
        _feed_traj(ros, node, 1.0)
        ros.spin_once(node, 1.0)
        _feed_traj(ros, node, 1.6, traj=False)
        ros.spin_once(node, 1.6)
    h = _health(node)
    assert h.ok is False and h.degraded is True
    if case != "missing":
        published = len(node.sent.get("/brains/b/trajectory", []))
        assert published == (1 if case in ("stale_pose", "stale_traj") else 0)


def test_control_mode_nominal_and_stale_hold(ros) -> None:
    node = ros.make(*MOD, mode="control")
    assert "/brains/b/trajectory" not in node.sent or node.sent["/brains/b/trajectory"] == []
    node.now_ns = round(2.0 * 1e9)
    ros.deliver(node, AW_CTRL, control(0.12, 0.4, 3.0))
    ros.spin_once(node, 2.0)
    cmd = node.sent["/brains/b/command"][-1]
    ref = control_msg_to_command(control(0.12, 0.4, 3.0), 2.0, 0)
    assert cmd.source == "B" and cmd.hold is False
    assert math.isclose(cmd.steering_tire_angle_rad, ref["steering_tire_angle_rad"])
    assert math.isclose(cmd.accel_mps2, ref["accel_mps2"])
    assert math.isclose(cmd.speed_ref_mps, ref["speed_ref_mps"])
    assert _health(node).ok is True and _health(node).degraded is False

    ros.spin_once(node, 2.2)  # control input older than stale_s
    cmd = node.sent["/brains/b/command"][-1]
    assert cmd.hold is True and cmd.steering_tire_angle_rad == 0.0
    assert math.isclose(cmd.accel_mps2, -3.0)
    assert _health(node).ok is False and _health(node).degraded is True

    missing = ros.make(*MOD, mode="control")
    ros.spin_once(missing, 1.0)
    cmd = missing.sent["/brains/b/command"][-1]
    assert cmd.hold is True and math.isclose(cmd.accel_mps2, -3.0)
    assert _health(missing).degraded is True


def test_invalid_mode_rejected(ros) -> None:
    with pytest.raises(ValueError):
        ros.make(*MOD, mode="stanley")


def test_backward_clock_jump_clears_cached_inputs(ros) -> None:
    node = ros.make(*MOD)
    _feed_traj(ros, node, 5.0)
    ros.spin_once(node, 5.0)
    assert _health(node).ok is True
    n = len(node.sent["/brains/b/trajectory"])

    ros.rewind(node, 1.0)
    ros.spin_once(node, 1.0)
    assert _health(node).ok is False and _health(node).degraded is True
    assert len(node.sent["/brains/b/trajectory"]) == n

    _feed_traj(ros, node, 1.1)
    ros.spin_once(node, 1.1)
    assert _health(node).ok is True
    assert len(node.sent["/brains/b/trajectory"]) == n + 1

    ctrl = ros.make(*MOD, mode="control")
    ctrl.now_ns = round(5.0 * 1e9)
    ros.deliver(ctrl, AW_CTRL, control(0.1, 0.0, 2.0))
    ros.spin_once(ctrl, 5.0)
    assert ctrl.sent["/brains/b/command"][-1].hold is False
    ros.rewind(ctrl, 1.0)
    ros.spin_once(ctrl, 1.0)
    assert ctrl.sent["/brains/b/command"][-1].hold is True


def test_entry_point_registered() -> None:
    tree = ast.parse(SETUP.read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "setup")
    eps = next(kw.value for kw in call.keywords if kw.arg == "entry_points")
    assert "adapter_node = autocar_autoware_adapter.adapter_node:main" in ast.literal_eval(eps)["console_scripts"]
