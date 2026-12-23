"""Shared Stanley/PID ROS 2 controller node (PR-04, D20).

One controller for Brains A, B, and C. vehicle.launch.py starts it as
shared_ctrl and remaps ~/trajectory and ~/command to
/brains/{active}/trajectory and /brains/{active}/command.

Each tick (rate_hz, default 50 Hz per D31) it takes the latest Trajectory,
the localization pose (rear axle, base_link) and the vehicle speed, evaluates
closest_frenet at the front axle as the G1 closed loop does, and publishes a
VehicleCommand from the unchanged StanleyPID.

Safe command: when the trajectory, pose, or state is missing, the trajectory
is empty or invalid, or pose/state/trajectory is stale, the node publishes
zero steer, accel -a_hold (the D30 comfort hold, 3.0 m/s^2), hold=True, and
resets the PID so the integrator does not wind up. A backward clock jump
clears cached inputs and the PID state.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node

from autocar_ctrl.bicycle import A_MAX, A_MIN, DELTA_MAX, L_TWIN
from autocar_ctrl.stanley import StanleyPID
from autocar_msgs.msg import Trajectory, VehicleCommand, VehicleState
from autocar_plan.simple_planner import closest_frenet

A_HOLD = 3.0  # D30 comfort hold
STAMP_EPS_S = 1e-6


def _quat_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class StanleyPidNode(Node):
    def __init__(self) -> None:
        super().__init__("stanley_pid_node")
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("stale_s", 0.08)
        self.declare_parameter("traj_stale_s", 0.5)
        self.declare_parameter("wheelbase_m", L_TWIN)
        self.declare_parameter("k", 2.4)
        self.declare_parameter("kp", 1.2)
        self.declare_parameter("ki", 0.05)
        self.declare_parameter("kd", 0.0)
        self.declare_parameter("delta_max", DELTA_MAX)
        self.declare_parameter("a_max", A_MAX)
        self.declare_parameter("a_min", A_MIN)
        self.declare_parameter("v_soft", 0.5)
        self.declare_parameter("a_hold", A_HOLD)
        self.declare_parameter("source", "shared_ctrl")

        def p(name: str) -> float:
            return float(self.get_parameter(name).value)

        rate_hz = p("rate_hz")
        self._dt = 1.0 / max(rate_hz, 1e-3)
        self._stale_s = p("stale_s")
        self._traj_stale_s = p("traj_stale_s")
        self._L = p("wheelbase_m")
        self._a_hold = p("a_hold")
        self._source = str(self.get_parameter("source").value)
        self._gains = dict(k=p("k"), kp=p("kp"), ki=p("ki"), kd=p("kd"), delta_max=p("delta_max"),
                           a_max=p("a_max"), a_min=p("a_min"), v_soft=p("v_soft"))
        self._ctrl = StanleyPID(self._L, **self._gains)

        self._traj: np.ndarray | None = None
        self._traj_stamp: float | None = None
        self._traj_at: float | None = None
        self._pose: tuple[float, float, float] | None = None
        self._pose_at: float | None = None
        self._v: float | None = None
        self._state_at: float | None = None
        self._seq = 0
        self._last_now = -math.inf

        self._jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=lambda _jump: self.reset(),
        )
        self._cmd_pub = self.create_publisher(VehicleCommand, "~/command", 10)
        self.create_subscription(Trajectory, "~/trajectory", self._on_traj, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", self._on_pose, 10)
        self.create_subscription(VehicleState, "/vehicle/state", self._on_state, 10)
        self.create_timer(self._dt, self._tick)

    def _now(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_now:  # e.g. a system clock step, which rcl does not report
            self.reset()
        self._last_now = now
        return now

    def reset(self) -> None:
        """Forget cached inputs and PID state (backward clock jump or new episode)."""
        self._traj = None
        self._traj_stamp = None
        self._traj_at = None
        self._pose = None
        self._pose_at = None
        self._v = None
        self._state_at = None
        self._reset_pid()
        self._last_now = -math.inf

    def _reset_pid(self) -> None:
        self._ctrl._ie = 0.0
        self._ctrl._pe = 0.0

    def _on_traj(self, msg: Trajectory) -> None:
        now = self._now()
        rows = []
        for pt in msg.points:
            q = pt.pose_map.orientation
            rows.append((float(pt.t), float(pt.pose_map.position.x), float(pt.pose_map.position.y),
                         _quat_yaw(float(q.x), float(q.y), float(q.z), float(q.w)), float(pt.v)))
        arr = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
        self._traj = arr if len(arr) >= 2 and np.all(np.isfinite(arr)) else None
        self._traj_stamp = _stamp_s(msg.header.stamp)
        self._traj_at = now

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pose = (float(p.x), float(p.y), _quat_yaw(float(q.x), float(q.y), float(q.z), float(q.w)))
        self._pose_at = self._now()

    def _on_state(self, msg: VehicleState) -> None:
        self._v = float(msg.v_mps)
        self._state_at = self._now()

    @staticmethod
    def _age_ok(t: float | None, now: float, limit: float) -> bool:
        # Stale both ways: a stamp from the future never counts as fresh.
        return t is not None and abs(now - t) <= limit + STAMP_EPS_S

    def _unsafe_reason(self, now: float) -> str:
        if self._traj_at is None:
            return "no_trajectory"
        if self._traj is None:
            return "empty_or_invalid_trajectory"
        if not (self._age_ok(self._traj_at, now, self._traj_stale_s)
                and self._age_ok(self._traj_stamp, now, self._traj_stale_s)):
            return "stale_trajectory"
        if self._pose is None or not self._age_ok(self._pose_at, now, self._stale_s):
            return "missing_or_stale_pose"
        if self._v is None or not self._age_ok(self._state_at, now, self._stale_s):
            return "missing_or_stale_state"
        if not all(map(math.isfinite, (*self._pose, self._v))):
            return "invalid_pose_or_state"
        return ""

    def _tick(self) -> None:
        now = self._now()
        reason = self._unsafe_reason(now)
        if reason:
            self._reset_pid()
            self._publish(now, 0.0, -self._a_hold, True)
            return
        x, y, yaw = self._pose
        fx, fy = x + self._L * math.cos(yaw), y + self._L * math.sin(yaw)
        e, theta_e, v_ref, _ = closest_frenet((fx, fy, yaw), self._traj)
        steer = self._ctrl.lateral(e, theta_e, self._v)
        accel = self._ctrl.longitudinal(self._v, v_ref, self._dt)
        self._publish(now, steer, accel, False)

    def _publish(self, now: float, steer: float, accel: float, hold: bool) -> None:
        cmd = VehicleCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.source = self._source
        cmd.steering_tire_angle_rad = float(steer)
        cmd.accel_mps2 = float(accel)
        cmd.hold = bool(hold)
        cmd.seq = int(self._seq)
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        self._cmd_pub.publish(cmd)


def main() -> None:
    rclpy.init()
    node = StanleyPidNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
