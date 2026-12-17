"""Command gate ROS node. /vehicle/command after RSS + occ + jerk."""
from __future__ import annotations

import math
from functools import partial

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node

from autocar_command_gate.gate import Cmd, CommandGate, select_lead, slice_to_xy
from autocar_msgs.msg import (
    BrainHealth,
    GateStatus,
    OccupancySlice,
    SupervisorState,
    TrackedObjects,
    Trajectory,
    VehicleCommand,
    VehicleState,
)

_ST = {0: "INIT", 1: "ARMING", 2: "RUNNING", 3: "DEGRADED", 4: "HOLD", 5: "ESTOP", 6: "DISENGAGED"}
_VERDICT = {"pass": 0, "clip": 1, "hold": 2}


class GateNode(Node):
    def __init__(self) -> None:
        super().__init__("gate_node")
        self._gate = CommandGate()
        self._sup = "INIT"
        self._sup_at: float | None = None
        self._active = 0  # SupervisorState.active_brain
        self._incoming: Cmd | None = None
        self._occ = np.zeros((0, 2), dtype=np.float32)
        self._occ_res = 0.0
        self._pose = (0.0, 0.0, 0.0)
        self._v = 0.0
        self._collision = False
        self._objects: list[tuple[int, float, float]] = []
        self._lengths: list[float] = []
        self._widths: list[float] = []
        self._yaws: list[float] = []
        self._paths: dict[int, np.ndarray] = {}  # planned path (map xy) per brain, for the lead corridor
        self._pub = self.create_publisher(VehicleCommand, "/vehicle/command", 10)
        self._status = self.create_publisher(GateStatus, "/gate/status", 10)
        self._health = self.create_publisher(BrainHealth, "/gate/health", 10)
        self.create_subscription(SupervisorState, "/supervisor/state", self._on_sup, 10)
        for brain, key in ((1, "a"), (2, "b"), (3, "c")):
            self.create_subscription(VehicleCommand, f"/brains/{key}/command", partial(self._on_cmd, brain), 10)
            self.create_subscription(Trajectory, f"/brains/{key}/trajectory", partial(self._on_traj, brain), 10)
        self.create_subscription(OccupancySlice, "/perception/occupancy_slice", self._on_occ, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", self._on_pose, 10)
        self.create_subscription(VehicleState, "/vehicle/state", self._on_state, 10)
        self.create_subscription(TrackedObjects, "/perception/tracked_objects", self._on_obj, 10)
        self.create_timer(0.02, self._tick)
        self._last_now = -math.inf
        # rcl reports a /clock rewind only through this callback; a rewind and
        # return between two clock reads is otherwise invisible.
        self._jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=lambda _jump: self._forget(),
        )

    def _now(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_now:  # e.g. a system clock step, which rcl does not report
            self._forget()
        self._last_now = now
        return now

    def _forget(self) -> None:
        """After a backward clock jump the cached supervisor state and command are
        not fresh again, however far the clock climbs back. ESTOP stays latched."""
        self._sup_at = None
        self._incoming = None
        self._last_now = -math.inf

    def _on_sup(self, msg: SupervisorState) -> None:
        self._sup = _ST.get(int(msg.state), "INIT")
        self._sup_at = self._now()
        if int(msg.active_brain) != self._active:
            self._active = int(msg.active_brain)
            self._incoming = None  # never replay the previous brain's command

    def _on_traj(self, brain: int, msg: Trajectory) -> None:
        xy = np.array([(pt.pose_map.position.x, pt.pose_map.position.y) for pt in msg.points], dtype=np.float64)
        if len(xy) >= 2:
            self._paths[brain] = xy.reshape(-1, 2)

    def _on_cmd(self, brain: int, msg: VehicleCommand) -> None:
        if brain != self._active:  # only the armed brain reaches the rack
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._incoming = Cmd(
            stamp, msg.steering_tire_angle_rad, msg.accel_mps2, bool(msg.hold), int(msg.seq), msg.source
        )

    def _on_occ(self, msg: OccupancySlice) -> None:
        self._occ = slice_to_xy(msg)
        self._occ_res = float(msg.resolution)

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math_yaw(q.x, q.y, q.z, q.w)
        self._pose = (p.x, p.y, yaw)

    def _on_state(self, msg: VehicleState) -> None:
        self._v = float(msg.v_mps)
        self._collision = bool(msg.collision)

    def _on_obj(self, msg: TrackedObjects) -> None:
        self._objects = [
            (int(o.classification), o.pose.position.x, o.pose.position.y) for o in msg.objects
        ]
        self._lengths = [float(o.dimensions.x) for o in msg.objects]
        self._widths = [float(o.dimensions.y) for o in msg.objects]
        self._yaws = [
            math_yaw(o.pose.orientation.x, o.pose.orientation.y, o.pose.orientation.z, o.pose.orientation.w)
            for o in msg.objects
        ]

    def _supervisor_state(self, now: float) -> str:
        """Last supervisor state; a silent supervisor counts as INIT (comfort HOLD)."""
        if self._sup == "ESTOP" or (self._sup_at is not None and 0.0 <= now - self._sup_at <= self._gate.p.stale_s):
            return self._sup
        return "INIT"

    def _tick(self) -> None:
        now = self._now()
        lead = select_lead(self._objects, self._pose, self._v, self._gate.p,
                           lengths=self._lengths, widths=self._widths, yaws=self._yaws,
                           path_xy=self._paths.get(self._active))
        out = self._gate.tick(
            now,
            self._incoming,
            self._supervisor_state(now),
            lead,
            self._occ,
            self._pose,
            self._v,
            self._collision,
            occ_cell_m=self._occ_res,
        )
        cmd = VehicleCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.source = out.cmd.source
        cmd.steering_tire_angle_rad = float(out.cmd.steer)
        cmd.accel_mps2 = float(out.cmd.accel)
        cmd.hold = bool(out.cmd.hold)
        cmd.seq = int(out.cmd.seq)
        self._pub.publish(cmd)
        st = GateStatus()
        st.header.stamp = cmd.header.stamp
        st.verdict = _VERDICT.get(out.verdict, 2)
        st.reason = out.reason
        st.v_target = self._v
        self._status.publish(st)
        h = BrainHealth()
        h.header.stamp = cmd.header.stamp
        h.brain = "gate"
        h.ok = True
        h.degraded = out.reason == "degraded"
        h.last_ok_stamp = now
        h.last_ms = 20.0
        self._health.publish(h)


def math_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> None:
    rclpy.init()
    node = GateNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
