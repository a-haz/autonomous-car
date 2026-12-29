"""ROS 2 adapter around gnss_sim.SimGnss. Simulation only.

Publishes sensor_msgs/NavSatFix on the topic loc_node subscribes to. It must
never run next to a real receiver, so vehicle.launch.py does not start it.

The true pose comes from pose.pose.position of the nav_msgs/Odometry on
truth_topic, by default /vehicle/wheel_odom. loc_node's gt backend reads ground
truth from the same field, so the simulator must put the true map pose there.
If it publishes drifting odometry instead, point truth_topic at a topic that
carries the true pose.

A fix is published from the pose callback and stamped with the node clock, so
the fixes stop when the pose stops. The publisher is reliable because loc_node
subscribes reliably, and a best effort publisher would not match it.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import rclpy
from nav_msgs.msg import Odometry
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix

from autocar_loc.ekf import GNSS_RATE_HZ, SIGMA_GNSS_M
from autocar_loc.loc_node import GNSS_TOPIC, WHEEL_ODOM_TOPIC
from autocar_vehicle_interface.gnss_sim import SIGMA_V_M, GnssFix, JumpWindow, SimGnss, TimeWindow

STATUS_FIX = 0  # sensor_msgs/NavSatStatus.STATUS_FIX
SERVICE_GPS = 1  # sensor_msgs/NavSatStatus.SERVICE_GPS
COVARIANCE_TYPE_DIAGONAL_KNOWN = 2  # sensor_msgs/NavSatFix


def _fix_msg(fix: GnssFix, stamp: object, frame_id: str) -> NavSatFix:
    msg = NavSatFix()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.status.status = STATUS_FIX
    msg.status.service = SERVICE_GPS
    msg.latitude = fix.lat_deg
    msg.longitude = fix.lon_deg
    msg.altitude = fix.alt_m
    msg.position_covariance = list(fix.cov)
    msg.position_covariance_type = COVARIANCE_TYPE_DIAGONAL_KNOWN
    return msg


class SimGnssNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_gnss_node")
        # Same origin parameters as loc_node. NaN means unset, which SimGnss refuses.
        self.declare_parameter("origin_lat_deg", float("nan"))
        self.declare_parameter("origin_lon_deg", float("nan"))
        self.declare_parameter("origin_alt_m", 0.0)
        self.declare_parameter("truth_topic", WHEEL_ODOM_TOPIC)
        self.declare_parameter("frame_id", "gnss_link")
        self.declare_parameter("seed", 0)
        self.declare_parameter("rate_hz", GNSS_RATE_HZ)
        self.declare_parameter("sigma_h_m", SIGMA_GNSS_M)
        self.declare_parameter("sigma_v_m", SIGMA_V_M)
        # One window of each kind. A duration of 0 means no window.
        self.declare_parameter("dropout_start_s", 0.0)
        self.declare_parameter("dropout_duration_s", 0.0)
        self.declare_parameter("jump_start_s", 0.0)
        self.declare_parameter("jump_duration_s", 0.0)
        self.declare_parameter("jump_x_m", 0.0)
        self.declare_parameter("jump_y_m", 0.0)

        def f(name: str) -> float:
            return float(self.get_parameter(name).value)

        dropouts = [TimeWindow(f("dropout_start_s"), f("dropout_duration_s"))] if f("dropout_duration_s") else []
        jumps = (
            [JumpWindow(f("jump_start_s"), f("jump_duration_s"), f("jump_x_m"), f("jump_y_m"))]
            if f("jump_duration_s")
            else []
        )
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._gnss = SimGnss(
            SimpleNamespace(lat_deg=f("origin_lat_deg"), lon_deg=f("origin_lon_deg"), alt_m=f("origin_alt_m")),
            seed=int(self.get_parameter("seed").value),
            sigma_h_m=f("sigma_h_m"),
            sigma_v_m=f("sigma_v_m"),
            rate_hz=f("rate_hz"),
            dropouts=dropouts,
            jumps=jumps,
        )
        self._pub = self.create_publisher(NavSatFix, GNSS_TOPIC, 10)
        self.create_subscription(Odometry, str(self.get_parameter("truth_topic").value), self._on_pose, 10)
        self._jump_handler = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1), on_clock_change=False),
            post_callback=lambda _jump: self._gnss.reset(),
        )

    def _on_pose(self, msg: Odometry) -> None:
        x, y = float(msg.pose.pose.position.x), float(msg.pose.pose.position.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        now = self.get_clock().now()
        fix = self._gnss.step(now.nanoseconds, x, y)
        if fix is not None:
            self._pub.publish(_fix_msg(fix, now.to_msg(), self._frame_id))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SimGnssNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
