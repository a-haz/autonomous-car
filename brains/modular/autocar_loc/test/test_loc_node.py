"""Host contract tests for LocNode using the rclpy stand-in in tests/conftest.py."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from autocar_bringup.launch_contract import DEFAULT_MAP, load_map_origin
from autocar_loc.ekf import T_SUSPECT_S
from autocar_loc.pose import (
    COV_UNUSED,
    FRAME_ID,
    ODOM_TOPIC,
    POSE_TOPIC,
    T_ABS_STALE_S,
    T_DEGRADED_MAX_S,
    UNHEALTHY_HOLD_S,
)
from tests.conftest import ros  # noqa: F401

MOD = ("autocar_loc.loc_node", "LocNode")
IMU_TOPIC = "/sensors/imu"
GNSS_TOPIC = "/sensors/gnss"
WHEEL_ODOM_TOPIC = "/vehicle/wheel_odom"
SUPERVISOR_HOLD_SERVICE = "/supervisor/hold"
EARTH_RADIUS_M = 6_378_137.0
FIGURE8_ORIGIN = load_map_origin(DEFAULT_MAP)
FIGURE8_CENTERLINE = Path(__file__).resolve().parents[4] / "maps" / "figure8_v0" / "centerline.csv"


def _xy_to_latlon(x_m: float, y_m: float, origin_lat: float, origin_lon: float) -> tuple[float, float]:
    lat = origin_lat + math.degrees(y_m / EARTH_RADIUS_M)
    lon = origin_lon + math.degrees(x_m / (EARTH_RADIUS_M * math.cos(math.radians(origin_lat))))
    return (lat, lon)


def _imu_msg(ros, gyro_z: float = 0.0, accel_x: float = 0.0):
    return ros.Msg(
        angular_velocity=ros.Msg(x=0.0, y=0.0, z=gyro_z),
        linear_acceleration=ros.Msg(x=accel_x, y=0.0, z=9.81),
    )


def _gnss_msg(
    ros,
    x_m: float,
    y_m: float,
    status: int = 0,
    origin_lat: float = FIGURE8_ORIGIN.lat_deg,
    origin_lon: float = FIGURE8_ORIGIN.lon_deg,
):
    lat, lon = _xy_to_latlon(x_m, y_m, origin_lat, origin_lon)
    return ros.Msg(
        status=ros.Msg(status=status),
        latitude=lat,
        longitude=lon,
        altitude=0.0,
    )


def _odom_msg(ros, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, v: float = 0.0):
    half = 0.5 * yaw
    return ros.Msg(
        pose=ros.Msg(
            pose=ros.Msg(
                position=ros.Msg(x=x, y=y, z=0.0),
                orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half)),
            )
        ),
        twist=ros.Msg(
            twist=ros.Msg(
                linear=ros.Msg(x=v, y=0.0, z=0.0),
                angular=ros.Msg(x=0.0, y=0.0, z=0.0),
            )
        ),
    )


def _make_ekf_node(ros, **extra: object):
    params = {
        "origin_lat_deg": FIGURE8_ORIGIN.lat_deg,
        "origin_lon_deg": FIGURE8_ORIGIN.lon_deg,
        **extra,
    }
    return ros.make(*MOD, **params)


def test_gnss_xy_round_trip_under_1cm_across_figure8_extent(ros) -> None:
    import importlib

    loc_mod = importlib.import_module("autocar_loc.loc_node")
    with FIGURE8_CENTERLINE.open(encoding="utf-8") as f:
        pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
    assert len(pts) > 100
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    # Include all centerline points plus bounding-box corners of the figure-8 extent.
    test_pts = pts + [
        (min(xs), min(ys)),
        (min(xs), max(ys)),
        (max(xs), min(ys)),
        (max(xs), max(ys)),
    ]
    max_err_m = 0.0
    for x, y in test_pts:
        lat, lon = loc_mod._xy_to_gnss(x, y, FIGURE8_ORIGIN.lat_deg, FIGURE8_ORIGIN.lon_deg)
        x_rt, y_rt = loc_mod._gnss_to_xy(lat, lon, FIGURE8_ORIGIN.lat_deg, FIGURE8_ORIGIN.lon_deg)
        err_m = math.hypot(x_rt - x, y_rt - y)
        max_err_m = max(max_err_m, err_m)
    assert max_err_m < 0.01


def test_unset_origin_rejects_gnss_and_leaves_loc_unhealthy(ros) -> None:
    node = ros.make(*MOD)
    for step in range(10):
        t = 1.0 + step * 0.02
        ros.deliver(node, IMU_TOPIC, _imu_msg(ros))
        ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, v=1.0))
        ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 10.0, -5.0))
        ros.spin_once(node, t)

    assert node.sent[POSE_TOPIC] == []
    assert node.sent[ODOM_TOPIC] == []
    assert not node.healthy
    warnings = [msg for lv, msg in node.logs if lv == "warning"]
    assert len(warnings) == 1
    assert "origin" in warnings[0].lower()


def test_configured_origin_maps_known_pose_fix(ros) -> None:
    node = _make_ekf_node(ros)
    target_x, target_y = 24.5, -41.25
    ros.deliver(node, IMU_TOPIC, _imu_msg(ros))
    ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, x=target_x, y=target_y, yaw=0.0, v=0.0))
    ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, target_x, target_y))
    ros.spin_once(node, 1.0)

    assert len(node.sent[POSE_TOPIC]) == 1
    pose = ros.last(node, POSE_TOPIC)
    assert math.hypot(pose.pose.pose.position.x - target_x, pose.pose.pose.position.y - target_y) < 0.01
    assert node.healthy


def test_no_pose_published_before_first_absolute_fix(ros) -> None:
    node = _make_ekf_node(ros)
    ros.deliver(node, IMU_TOPIC, _imu_msg(ros, gyro_z=0.0, accel_x=0.0))
    ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, v=2.0))
    ros.spin_once(node, 1.0)
    assert node.sent[POSE_TOPIC] == []
    assert node.sent[ODOM_TOPIC] == []

    # GNSS with NO_FIX status (-1) also must not initialize the filter.
    ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 1.0, 2.0, status=-1))
    ros.spin_once(node, 1.02)
    assert node.sent[POSE_TOPIC] == []
    assert node.sent[ODOM_TOPIC] == []


def test_nominal_imu_odom_gnss_publishes_pose_and_odom_with_sane_covariance(ros) -> None:
    node = _make_ekf_node(ros)
    v = 4.0
    for step in range(50):  # 1.0 s at 50 Hz
        t = 1.0 + (step + 1) * 0.02
        x_true = v * (step * 0.02)
        ros.deliver(node, IMU_TOPIC, _imu_msg(ros, gyro_z=0.0, accel_x=0.0))
        ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, x=x_true, y=0.0, yaw=0.0, v=v))
        if step % 5 == 0:  # 10 Hz GNSS
            ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, x_true, 0.0))
        ros.spin_once(node, t)

    assert len(node.sent[POSE_TOPIC]) == 50
    assert len(node.sent[ODOM_TOPIC]) == 50
    pose_msg = ros.last(node, POSE_TOPIC)
    odom_msg = ros.last(node, ODOM_TOPIC)

    assert pose_msg.header.frame_id == FRAME_ID
    assert odom_msg.header.frame_id == FRAME_ID
    assert abs(pose_msg.pose.pose.position.x - v * (49 * 0.02)) < 0.25
    assert abs(pose_msg.pose.pose.position.y) < 0.25
    assert abs(odom_msg.twist.twist.linear.x - v) < 0.25

    cov = pose_msg.pose.covariance
    assert len(cov) == 36
    sigma_xy = math.sqrt(cov[0] + cov[7])
    assert 0.0 < sigma_xy < 0.5
    assert cov[14] == COV_UNUSED  # z
    assert cov[21] == COV_UNUSED  # roll
    assert cov[28] == COV_UNUSED  # pitch
    assert node.healthy
    assert not node.hold_required
    assert node.clients.get(SUPERVISOR_HOLD_SERVICE, []) == []


def test_gnss_outage_becomes_unhealthy_and_escalates_to_hold(ros) -> None:
    node = _make_ekf_node(ros)
    ros.deliver(node, IMU_TOPIC, _imu_msg(ros))
    ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, v=1.0))
    ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 0.0, 0.0))
    ros.spin_once(node, 1.0)
    assert node.healthy

    # Drop GNSS and tick past T_ABS_STALE_S + UNHEALTHY_HOLD_S + T_DEGRADED_MAX_S.
    unhealthy_at = None
    total_steps = int((T_ABS_STALE_S + UNHEALTHY_HOLD_S + T_DEGRADED_MAX_S + 0.5) / 0.02)
    for step in range(1, total_steps + 1):
        t = 1.0 + step * 0.02
        ros.deliver(node, IMU_TOPIC, _imu_msg(ros))
        ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, v=1.0))
        ros.spin_once(node, t)
        if unhealthy_at is None and not node.healthy:
            unhealthy_at = step * 0.02

    assert unhealthy_at is not None
    assert unhealthy_at >= T_ABS_STALE_S + UNHEALTHY_HOLD_S - 0.02
    assert not node.healthy
    assert node.hold_required
    assert len(node.clients[SUPERVISOR_HOLD_SERVICE]) == 1


def test_gnss_jump_rejected_by_gate_and_latches_hold(ros) -> None:
    node = _make_ekf_node(ros)
    t = 1.0
    # Warm up for 0.5 s at origin so covariance is tight.
    for step in range(25):
        t += 0.02
        ros.deliver(node, IMU_TOPIC, _imu_msg(ros))
        ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, v=0.0))
        if step % 5 == 0:
            ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 0.0, 0.0))
        ros.spin_once(node, t)

    assert node.ekf is not None
    accepted_before = node.ekf.n_fix_accepted

    # Inject a 25 m GNSS jump; gate must reject it and keep the pose near origin.
    t += 0.02
    ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 25.0, 0.0))
    ros.spin_once(node, t)
    assert node.ekf.n_fix_rejected == 1
    assert node.ekf.n_fix_accepted == accepted_before
    assert abs(ros.last(node, POSE_TOPIC).pose.pose.position.x) < 0.25

    # Sustained rejected jumps past T_SUSPECT_S latch gnss_suspect and trigger HOLD.
    for _ in range(int((T_SUSPECT_S + 0.4) / 0.1)):
        for _ in range(5):
            t += 0.02
            ros.spin_once(node, t)
        ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 25.0, 0.0))
        t += 0.02
        ros.spin_once(node, t)

    assert node.ekf.gnss_suspect
    assert node.hold_required
    assert len(node.clients[SUPERVISOR_HOLD_SERVICE]) == 1


def test_gt_backend_uses_gt_ins_stub(ros) -> None:
    node = ros.make(*MOD, backend="gt")
    # No pose before warmup (first wheel_odom).
    ros.spin_once(node, 1.0)
    assert node.sent[POSE_TOPIC] == []

    ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, x=12.5, y=-3.25, yaw=0.4, v=5.0))
    ros.spin_once(node, 1.02)

    assert len(node.sent[POSE_TOPIC]) == 1
    assert len(node.sent[ODOM_TOPIC]) == 1
    pose = ros.last(node, POSE_TOPIC)
    assert pose.header.frame_id == FRAME_ID
    assert math.isclose(pose.pose.pose.position.x, 12.5, abs_tol=1e-6)
    assert math.isclose(pose.pose.pose.position.y, -3.25, abs_tol=1e-6)
    assert pose.pose.covariance[14] == COV_UNUSED
    assert node.healthy
    assert not node.hold_required


def test_invalid_backend_raises_value_error(ros) -> None:
    with pytest.raises(ValueError, match="unsupported backend"):
        ros.make(*MOD, backend="ndt_magic")


def test_backward_clock_jump_resets_filter_and_cached_inputs(ros) -> None:
    node = _make_ekf_node(ros)
    ros.deliver(node, IMU_TOPIC, _imu_msg(ros, gyro_z=0.1, accel_x=0.5))
    ros.deliver(node, WHEEL_ODOM_TOPIC, _odom_msg(ros, x=5.0, y=1.0, yaw=0.2, v=3.0))
    ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 5.0, 1.0))
    ros.spin_once(node, 10.0)
    assert len(node.sent[POSE_TOPIC]) == 1

    # Backward clock jump triggers registered jump callback, resetting filter & caches.
    ros.rewind(node, 2.0)
    assert node.last_estimate is None
    assert not node.healthy
    assert not node.hold_required

    # Without a new GNSS fix after the reset, no pose is published.
    ros.spin_once(node, 2.02)
    assert len(node.sent[POSE_TOPIC]) == 1

    # A fresh GNSS fix re-initializes cleanly at the new location.
    ros.deliver(node, GNSS_TOPIC, _gnss_msg(ros, 10.0, -2.0))
    ros.spin_once(node, 2.04)
    assert len(node.sent[POSE_TOPIC]) == 2
    assert math.isclose(ros.last(node, POSE_TOPIC).pose.pose.position.x, 10.0, abs_tol=1e-3)
    assert math.isclose(ros.last(node, POSE_TOPIC).pose.pose.position.y, -2.0, abs_tol=1e-3)
    assert node.healthy
