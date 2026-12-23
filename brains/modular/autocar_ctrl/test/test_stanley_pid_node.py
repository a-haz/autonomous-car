"""Host contract tests for the shared StanleyPidNode under the rclpy stand-in in tests/conftest.py."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from autocar_ctrl.bicycle import L_TWIN
from autocar_ctrl.stanley import StanleyPID
from autocar_plan.simple_planner import closest_frenet
from tests.conftest import ros  # noqa: F401

MOD = ("autocar_ctrl.stanley_pid_node", "StanleyPidNode")
SETUP = Path(__file__).resolve().parents[1] / "setup.py"
DT = 0.02


def _traj_msg(ros, t: float, pts: list[tuple[float, float, float, float]]):
    """pts: (x, y, yaw, v) in map frame."""
    out = []
    for k, (x, y, yaw, v) in enumerate(pts):
        out.append(ros.Msg(
            t=0.1 * k,
            pose_map=ros.Msg(
                position=ros.Msg(x=x, y=y, z=0.0),
                orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw)),
            ),
            v=v,
        ))
    return ros.Msg(header=ros.Msg(stamp=ros.stamp(t)), source="A", points=out)


def _straight(v: float = 5.0, y: float = 0.0, n: int = 64):
    return [(0.5 * k, y, 0.0, v) for k in range(n)]


def _pose_msg(ros, x: float, y: float, yaw: float):
    return ros.Msg(pose=ros.Msg(pose=ros.Msg(
        position=ros.Msg(x=x, y=y, z=0.0),
        orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw)),
    )))


def _feed(ros, node, t: float, *, traj=None, pose=(0.0, 0.0, 0.0), v: float | None = 5.0) -> None:
    node.now_ns = round(t * 1e9)
    if traj is not None:
        ros.deliver(node, "~/trajectory", _traj_msg(ros, t, traj))
    if pose is not None:
        ros.deliver(node, "/localization/pose", _pose_msg(ros, *pose))
    if v is not None:
        ros.deliver(node, "/vehicle/state", ros.Msg(v_mps=v))


def _last(node):
    return node.sent["~/command"][-1]


def test_nominal_tracking_matches_stanley_pid_and_steering_sign(ros) -> None:
    node = ros.make(*MOD)
    ref = StanleyPID(L_TWIN)
    pts = _straight(v=5.0)
    # Rear axle at x=0, path 0.3 m to the left of the front axle -> steer left (positive).
    for k in range(3):
        t = 1.0 + DT * k
        _feed(ros, node, t, traj=pts, pose=(0.0, 0.3, 0.0), v=4.0)
        ros.spin_once(node, t)
        cmd = _last(node)
        import numpy as np
        arr = np.array([(0.1 * j, x, y, yaw, v) for j, (x, y, yaw, v) in enumerate(pts)])
        e, th, vref, _ = closest_frenet((L_TWIN, 0.3, 0.0), arr)
        assert math.isclose(cmd.steering_tire_angle_rad, ref.lateral(e, th, 4.0), abs_tol=1e-9)
        assert math.isclose(cmd.accel_mps2, ref.longitudinal(4.0, vref, DT), abs_tol=1e-9)
        assert cmd.hold is False
        assert cmd.seq == k
        assert cmd.header.stamp.sec == 1
    assert _last(node).steering_tire_angle_rad < 0.0  # path is to the right of the car

    node_l = ros.make(*MOD)
    _feed(ros, node_l, 1.0, traj=pts, pose=(0.0, -0.3, 0.0), v=4.0)
    ros.spin_once(node_l, 1.0)
    assert _last(node_l).steering_tire_angle_rad > 0.0  # path is to the left

    node_h = ros.make(*MOD)
    _feed(ros, node_h, 1.0, traj=_straight(v=3.0), pose=(0.0, 0.0, 0.0), v=3.0)
    ros.spin_once(node_h, 1.0)
    on_path = _last(node_h)
    assert abs(on_path.steering_tire_angle_rad) < 1e-9 and abs(on_path.accel_mps2) < 1e-9


@pytest.mark.parametrize("case", ("missing", "empty", "stale_pose", "stale_state", "stale_traj"))
def test_unsafe_inputs_publish_zero_steer_comfort_hold(ros, case: str) -> None:
    node = ros.make(*MOD)
    pts = _straight(v=5.0)
    if case == "missing":
        ros.spin_once(node, 1.0)
    elif case == "empty":
        _feed(ros, node, 1.0, traj=[], pose=(0.0, 0.3, 0.0))
        ros.spin_once(node, 1.0)
    elif case == "stale_traj":
        _feed(ros, node, 1.0, traj=pts, pose=(0.0, 0.3, 0.0), v=2.0)
        for k in range(1, 30):  # pose and state stay fresh, trajectory ages past 0.5 s
            t = 1.0 + DT * k
            _feed(ros, node, t, pose=(0.0, 0.3, 0.0), v=2.0)
            ros.spin_once(node, t)
    else:
        _feed(ros, node, 1.0, traj=pts, pose=(0.0, 0.3, 0.0), v=2.0)
        ros.spin_once(node, 1.0)
        assert _last(node).hold is False
        t = 1.1
        node.now_ns = round(t * 1e9)
        ros.deliver(node, "~/trajectory", _traj_msg(ros, t, pts))
        if case == "stale_state":
            ros.deliver(node, "/localization/pose", _pose_msg(ros, 0.0, 0.3, 0.0))
        else:
            ros.deliver(node, "/vehicle/state", ros.Msg(v_mps=2.0))
        ros.spin_once(node, t)
    cmd = _last(node)
    assert cmd.hold is True
    assert cmd.steering_tire_angle_rad == 0.0
    assert math.isclose(cmd.accel_mps2, -3.0)
    assert node._ctrl._ie == 0.0 and node._ctrl._pe == 0.0


def test_pid_does_not_wind_up_while_unsafe(ros) -> None:
    node = ros.make(*MOD)
    pts = _straight(v=5.0)
    for k in range(20):  # no pose: speed error would otherwise integrate
        t = 1.0 + DT * k
        _feed(ros, node, t, traj=pts, pose=None, v=0.0)
        ros.spin_once(node, t)
        assert _last(node).hold is True
    assert node._ctrl._ie == 0.0
    t = 1.4
    _feed(ros, node, t, traj=pts, pose=(0.0, 0.0, 0.0), v=5.0)
    ros.spin_once(node, t)
    assert _last(node).hold is False and abs(_last(node).accel_mps2) < 1e-9


def test_backward_clock_jump_resets_inputs_and_pid(ros) -> None:
    node = ros.make(*MOD)
    pts = _straight(v=5.0)
    for k in range(5):
        t = 5.0 + DT * k
        _feed(ros, node, t, traj=pts, pose=(0.0, 0.0, 0.0), v=3.0)
        ros.spin_once(node, t)
    assert _last(node).hold is False
    assert node._ctrl._ie != 0.0

    ros.rewind(node, 1.0)
    ros.spin_once(node, 1.0)
    cmd = _last(node)
    assert cmd.hold is True and cmd.steering_tire_angle_rad == 0.0
    assert math.isclose(cmd.accel_mps2, -3.0)
    assert node._ctrl._ie == 0.0 and node._ctrl._pe == 0.0

    _feed(ros, node, 1.02, traj=pts, pose=(0.0, 0.0, 0.0), v=5.0)
    ros.spin_once(node, 1.02)
    assert _last(node).hold is False


def test_entry_point_registered() -> None:
    tree = ast.parse(SETUP.read_text())
    setup_call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "setup")
    eps = next(kw.value for kw in setup_call.keywords if kw.arg == "entry_points")
    scripts = ast.literal_eval(eps)["console_scripts"]
    assert "stanley_pid_node = autocar_ctrl.stanley_pid_node:main" in scripts
    from autocar_ctrl import stanley_pid_node
    assert callable(stanley_pid_node.main)
