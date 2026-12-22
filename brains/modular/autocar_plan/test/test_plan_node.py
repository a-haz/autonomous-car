"""Host contract tests for PlanNode using the rclpy stand-in in tests/conftest.py."""
from __future__ import annotations

import math

import numpy as np
import pytest

from autocar_plan.simple_planner import CLASS_STATIC, DT, LIGHT_RED, N

LIGHT_GREEN = 3
from tests.conftest import ros  # noqa: F401

MOD = ("autocar_plan.plan_node", "PlanNode")


def _pose_msg(ros, x: float, y: float, yaw: float):
    return ros.Msg(
        pose=ros.Msg(
            pose=ros.Msg(
                position=ros.Msg(x=x, y=y, z=0.0),
                orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw)),
            )
        )
    )


def _state_msg(ros, v: float):
    return ros.Msg(v_mps=v)


def _feed_pose_state(ros, node, t: float, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, v: float = 5.0) -> None:
    node.now_ns = round(t * 1e9)
    ros.deliver(node, "/localization/pose", _pose_msg(ros, x, y, yaw))
    ros.deliver(node, "/vehicle/state", _state_msg(ros, v))


def _lights_msg(ros, items: list[tuple[int, int]]):
    return ros.Msg(lights=[ros.Msg(lanelet_id=lid, light_state=st) for lid, st in items])


def _static_obj_msg(ros, pts: list[tuple[float, float]]):
    objs = []
    for x, y in pts:
        objs.append(
            ros.Msg(
                classification=CLASS_STATIC,
                pose=ros.Msg(position=ros.Msg(x=x, y=y, z=0.0)),
                twist=ros.Msg(linear=ros.Msg(x=0.0, y=0.0, z=0.0)),
            )
        )
    return ros.Msg(objects=objs)


@pytest.mark.parametrize("mode", ("centerline", "lattice"))
def test_plan_node_publishes_64_pt_trajectory_and_health(ros, mode: str) -> None:
    node = ros.make(*MOD, mode=mode)
    _feed_pose_state(ros, node, t=1.0, x=0.0, y=0.0, yaw=0.0, v=5.0)
    ros.spin_once(node, 1.0)

    traj = ros.last(node, "/brains/a/trajectory")
    assert traj.source == "A"
    assert traj.header.frame_id == "map"
    assert traj.header.stamp.sec == 1 and traj.header.stamp.nanosec == 0
    assert len(traj.points) == N
    assert math.isclose(traj.points[0].t, 0.0)
    assert math.isclose(traj.points[-1].t, (N - 1) * DT, abs_tol=1e-6)
    assert all(pt.v > 0.0 for pt in traj.points)

    health = ros.last(node, "/brains/a/health")
    assert health.brain == "A"
    assert health.ok is True
    assert health.degraded is False
    assert math.isclose(health.last_ok_stamp, 1.0)


@pytest.mark.parametrize("mode", ("centerline", "lattice"))
def test_plan_node_binds_red_light_by_lanelet_and_ignores_decoy(ros, mode: str) -> None:
    # maps/figure8_v0/stop_lines.csv has lanelet 1 at s = 60.0 m; start near s = 50 m.
    node = ros.make(*MOD, mode=mode)
    # Find a point ~10 m before the stop line on the loaded lane.
    idx = int(np.argmin(np.abs(node._planner._s - 50.0)))
    x0, y0 = float(node._planner.lane[idx, 0]), float(node._planner.lane[idx, 1])
    x1, y1 = float(node._planner.lane[idx + 1, 0]), float(node._planner.lane[idx + 1, 1])
    yaw0 = math.atan2(y1 - y0, x1 - x0)

    _feed_pose_state(ros, node, t=2.0, x=x0, y=y0, yaw=yaw0, v=5.0)
    # Decoy lanelet 99 RED, own lanelet 1 GREEN -> cruise speed unaffected.
    ros.deliver(node, "/map/lights", _lights_msg(ros, [(99, LIGHT_RED), (1, LIGHT_GREEN)]))
    ros.spin_once(node, 2.0)
    traj_decoy = ros.last(node, "/brains/a/trajectory")
    assert traj_decoy.points[-1].v > 4.5

    # Own lanelet 1 RED -> speed ramps down to stop before the stop line.
    _feed_pose_state(ros, node, t=2.1, x=x0, y=y0, yaw=yaw0, v=5.0)
    ros.deliver(node, "/map/lights", _lights_msg(ros, [(1, LIGHT_RED)]))
    ros.spin_once(node, 2.1)
    traj_red = ros.last(node, "/brains/a/trajectory")
    assert traj_red.points[-1].v < 0.5
    assert traj_red.points[-1].v < traj_decoy.points[-1].v


def test_lattice_avoids_off_center_obstacle_and_flags_degraded_when_blocked_or_stale(ros) -> None:
    node = ros.make(*MOD, mode="lattice")

    # Missing pose -> degraded=True, ok=False, no trajectory published.
    ros.spin_once(node, 1.0)
    h_miss = ros.last(node, "/brains/a/health")
    assert h_miss.ok is False and h_miss.degraded is True
    assert node.sent["/brains/a/trajectory"] == []

    # Off-center static obstacle +0.65 m left of lane at s=12 m -> lattice shifts right (lat_m < 0).
    idx = int(np.argmin(np.abs(node._planner._s - 12.0)))
    lx, ly = float(node._planner.lane[idx, 0]), float(node._planner.lane[idx, 1])
    lyaw = math.atan2(
        float(node._planner.lane[idx + 1, 1] - ly),
        float(node._planner.lane[idx + 1, 0] - lx),
    )
    obs_x = lx - 0.65 * math.sin(lyaw)
    obs_y = ly + 0.65 * math.cos(lyaw)
    _feed_pose_state(ros, node, t=2.0, x=0.0, y=0.0, yaw=0.0, v=5.0)
    ros.deliver(node, "/perception/tracked_objects", _static_obj_msg(ros, [(obs_x, obs_y)]))
    ros.spin_once(node, 2.0)
    h_avoid = ros.last(node, "/brains/a/health")
    traj_avoid = ros.last(node, "/brains/a/trajectory")
    assert h_avoid.ok is True and h_avoid.degraded is False
    assert node._planner.last_result is not None and node._planner.last_result.selected is not None
    assert node._planner.last_result.selected.lat_m < 0.0
    assert all(pt.v > 0.0 for pt in traj_avoid.points)

    # Full wall across all lateral offsets via OccupancySlice -> degraded=True and v=0 stop trajectory.
    cells = np.zeros((40, 40), dtype=np.uint8)
    cells[:, 10:15] = 255  # wall spanning y in [-4, +4] at x in [7, 8]
    occ = ros.Msg(
        resolution=0.2,
        width=40,
        height=40,
        origin_x=5.0,
        origin_y=-4.0,
        inflate_m=0.0,
        cells=cells.ravel().tolist(),
    )
    _feed_pose_state(ros, node, t=2.1, x=0.0, y=0.0, yaw=0.0, v=5.0)
    ros.deliver(node, "/perception/occupancy_slice", occ)
    ros.spin_once(node, 2.1)
    h_blk = ros.last(node, "/brains/a/health")
    traj_blk = ros.last(node, "/brains/a/trajectory")
    assert h_blk.degraded is True
    assert all(pt.v == 0.0 for pt in traj_blk.points)

    # Stale pose (> stale_s=0.5s later without new pose) -> ok=False, degraded=True.
    ros.spin_once(node, 3.0)
    h_stale = ros.last(node, "/brains/a/health")
    assert h_stale.ok is False and h_stale.degraded is True


def test_plan_node_backward_clock_jump_resets_cached_inputs(ros) -> None:
    node = ros.make(*MOD, mode="centerline")
    _feed_pose_state(ros, node, t=5.0, x=0.0, y=0.0, yaw=0.0, v=5.0)
    ros.spin_once(node, 5.0)
    assert ros.last(node, "/brains/a/health").ok is True
    n_traj = len(node.sent["/brains/a/trajectory"])

    # Backward clock jump clears cached pose/state so ticking without fresh inputs reports degraded.
    ros.rewind(node, 1.0)
    ros.spin_once(node, 1.0)
    h = ros.last(node, "/brains/a/health")
    assert h.ok is False and h.degraded is True
    assert len(node.sent["/brains/a/trajectory"]) == n_traj

    # Fresh inputs after rewind restore healthy planning.
    _feed_pose_state(ros, node, t=1.1, x=0.0, y=0.0, yaw=0.0, v=5.0)
    ros.spin_once(node, 1.1)
    assert ros.last(node, "/brains/a/health").ok is True
    assert len(node.sent["/brains/a/trajectory"]) == n_traj + 1
