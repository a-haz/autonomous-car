"""Brain B ROS 2 adapter node (PR-09a).

vehicle.launch.py starts this node for active_brain B with mode "traj".

mode "traj" (default): /planning/scenario_planning/trajectory and
/localization/pose go through the unchanged autoware_to_autocar, and the
64 x 0.1 s result is published on /brains/b/trajectory for the shared
stanley_pid_node. BrainHealth on /brains/b/health is degraded when the
trajectory or pose is missing or stale, when the trajectory has fewer than
2 points or times that do not increase (nothing is published then), or when
the Autoware horizon is under 2 s.

mode "control": /control/command/control_cmd goes through the unchanged
control_msg_to_command and is published on /brains/b/command. When the
control input is missing or stale the node publishes the D30 comfort hold
(steer 0, accel -3.0, hold True) and degraded health.

Autoware message packages are not installed on the host, and convert.py
reads messages by attribute, so the subscriptions use placeholder types
when autoware_planning_msgs / autoware_control_msgs cannot be imported.
A backward clock jump clears cached inputs.
"""
from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node

from autocar_autoware_adapter.convert import N, autoware_to_autocar, control_msg_to_command, quat_yaw
from autocar_msgs.msg import BrainHealth, Trajectory, TrajectoryPoint, VehicleCommand

MODES = ("traj", "control")
A_HOLD = 3.0  # D30 comfort hold
STALE_S = 0.08  # D31
TRAJ_STALE_S = 0.5  # Autoware trajectories arrive slower than the 50 Hz control loop
STAMP_EPS_S = 1e-6


class _AutowareTrajectory:
    """Placeholder subscription type when autoware_planning_msgs is not installed."""


class _AutowareControl:
    """Placeholder subscription type when autoware_control_msgs is not installed."""


def _aw_trajectory_type():
    try:
        from autoware_planning_msgs.msg import Trajectory as AwTrajectory
        return AwTrajectory
    except ImportError:
        return _AutowareTrajectory


def _aw_control_type():
    try:
        from autoware_control_msgs.msg import Control as AwControl
        return AwControl
    except ImportError:
        return _AutowareControl


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class AdapterNode(Node):
    def __init__(self) -> None:
        super().__init__("adapter_node")
        self.declare_parameter("mode", "traj")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("stale_s", STALE_S)
        self.declare_parameter("traj_stale_s", TRAJ_STALE_S)
        self.declare_parameter("a_hold", A_HOLD)

        self._mode = str(self.get_parameter("mode").value)
        if self._mode not in MODES:
            raise ValueError(f"adapter mode must be 'traj' or 'control', got {self._mode!r}")
        rate_hz = float(self.get_parameter("rate_hz").value)
        self._stale_s = float(self.get_parameter("stale_s").value)
        self._traj_stale_s = float(self.get_parameter("traj_stale_s").value)
        self._a_hold = float(self.get_parameter("a_hold").value)

        self._seq = 0
        self._last_ok_stamp = 0.0
        self._last_now = -math.inf
        self._clear()

        self._jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=lambda _jump: self.reset(),
        )
        self._health_pub = self.create_publisher(BrainHealth, "/brains/b/health", 10)
        if self._mode == "traj":
            self._traj_pub = self.create_publisher(Trajectory, "/brains/b/trajectory", 10)
            self.create_subscription(_aw_trajectory_type(), "/planning/scenario_planning/trajectory",
                                     self._on_traj, 10)
            self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", self._on_pose, 10)
        else:
            self._cmd_pub = self.create_publisher(VehicleCommand, "/brains/b/command", 10)
            self.create_subscription(_aw_control_type(), "/control/command/control_cmd", self._on_control, 10)
        self.create_timer(1.0 / max(rate_hz, 1e-3), self._tick)

    def _clear(self) -> None:
        self._aw_traj = None
        self._aw_traj_at: float | None = None
        self._pose: tuple[float, float, float] | None = None
        self._pose_at: float | None = None
        self._control = None
        self._control_at: float | None = None

    def _now(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_now:  # e.g. a system clock step, which rcl does not report
            self.reset()
        self._last_now = now
        return now

    def reset(self) -> None:
        """Forget cached inputs (backward clock jump or new episode)."""
        self._clear()
        self._last_now = -math.inf

    def _on_traj(self, msg) -> None:
        self._aw_traj = msg
        self._aw_traj_at = self._now()

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pose = (float(p.x), float(p.y), quat_yaw(q))
        self._pose_at = self._now()

    def _on_control(self, msg) -> None:
        self._control = msg
        self._control_at = self._now()

    @staticmethod
    def _fresh(t: float | None, now: float, limit: float) -> bool:
        # Stale both ways: a stamp from the future never counts as fresh.
        return t is not None and abs(now - t) <= limit + STAMP_EPS_S

    def _publish_health(self, stamp, *, ok: bool, degraded: bool, note: str) -> None:
        h = BrainHealth()
        h.header.stamp = stamp
        h.brain = "B"
        h.ok = bool(ok)
        h.degraded = bool(degraded)
        h.last_ok_stamp = float(self._last_ok_stamp)
        h.last_ms = 0.0
        h.engine_sha256 = ""
        h.note = note
        self._health_pub.publish(h)

    def _tick(self) -> None:
        now = self._now()
        stamp = self.get_clock().now().to_msg()
        if self._mode == "traj":
            self._tick_traj(now, stamp)
        else:
            self._tick_control(now, stamp)

    def _tick_traj(self, now: float, stamp) -> None:
        if self._aw_traj is None or not self._fresh(self._aw_traj_at, now, self._traj_stale_s):
            self._publish_health(stamp, ok=False, degraded=True, note="missing_or_stale_trajectory")
            return
        if self._pose is None or not self._fresh(self._pose_at, now, self._stale_s):
            self._publish_health(stamp, ok=False, degraded=True, note="missing_or_stale_pose")
            return
        try:
            out = autoware_to_autocar(self._aw_traj.points, _stamp_s(self._aw_traj.header.stamp), self._pose)
        except (ValueError, AttributeError, TypeError) as exc:
            self._publish_health(stamp, ok=False, degraded=True, note=f"invalid_trajectory: {exc}")
            return
        self._traj_pub.publish(self._to_trajectory_msg(out, stamp))
        self._last_ok_stamp = now
        degraded = bool(out["degraded"])
        self._publish_health(stamp, ok=True, degraded=degraded,
                             note="short_horizon" if degraded else "traj")

    def _to_trajectory_msg(self, out: dict, stamp) -> Trajectory:
        msg = Trajectory()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.source = out["source"]
        msg.reasoning = out["reasoning"]
        msg.nav_text = out["nav_text"]
        pts = []
        for p in out["points"][:N]:
            pt = TrajectoryPoint()
            pt.t = float(p["t"])
            pt.pose_map.position.x = float(p["x_map"])
            pt.pose_map.position.y = float(p["y_map"])
            pt.pose_map.position.z = 0.0
            yaw = float(p["yaw_map"])
            pt.pose_map.orientation.x = 0.0
            pt.pose_map.orientation.y = 0.0
            pt.pose_map.orientation.z = math.sin(0.5 * yaw)
            pt.pose_map.orientation.w = math.cos(0.5 * yaw)
            pt.x_ego = float(p["x_ego"])
            pt.y_ego = float(p["y_ego"])
            pt.z_ego = 0.0
            pt.yaw_ego = float(p["yaw_ego"])
            pt.v = float(p["v"])
            pt.a = float(p["a"])
            pt.kappa = float(p["kappa"])
            pts.append(pt)
        msg.points = pts
        return msg

    def _tick_control(self, now: float, stamp) -> None:
        fresh = self._control is not None and self._fresh(self._control_at, now, self._stale_s)
        cmd = None
        if fresh:
            try:
                cmd = control_msg_to_command(self._control, now, self._seq)
            except (AttributeError, TypeError, ValueError):
                cmd = None
        if cmd is None:
            self._publish_cmd(stamp, 0.0, -self._a_hold, True, 0.0, 0, 0)
            self._publish_health(stamp, ok=False, degraded=True, note="missing_or_stale_control")
            return
        self._publish_cmd(stamp, cmd["steering_tire_angle_rad"], cmd["accel_mps2"], cmd["hold"],
                          cmd["speed_ref_mps"], cmd["gear"], cmd["blinker"])
        self._last_ok_stamp = now
        self._publish_health(stamp, ok=True, degraded=False, note="control")

    def _publish_cmd(self, stamp, steer: float, accel: float, hold: bool, speed_ref: float,
                     gear: int, blinker: int) -> None:
        cmd = VehicleCommand()
        cmd.header.stamp = stamp
        cmd.source = "B"
        cmd.steering_tire_angle_rad = float(steer)
        cmd.accel_mps2 = float(accel)
        cmd.speed_ref_mps = float(speed_ref)
        cmd.gear = int(gear)
        cmd.blinker = int(blinker)
        cmd.hold = bool(hold)
        cmd.seq = int(self._seq)
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        self._cmd_pub.publish(cmd)


def main() -> None:
    rclpy.init()
    node = AdapterNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
