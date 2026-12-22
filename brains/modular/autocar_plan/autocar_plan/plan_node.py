"""Brain A ROS 2 planner node (PR-05 / PR-08).

Publishes a 64 x 0.1 s Trajectory on /brains/a/trajectory and BrainHealth on
/brains/a/health at rate_hz (default 10 Hz), selecting CenterlinePlanner
(mode="centerline") or LatticePlanner (mode="lattice") via make_planner.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from numpy.typing import NDArray
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node

from autocar_ctrl.bicycle import wrap
from autocar_msgs.msg import (
    BrainHealth,
    OccupancySlice,
    PredictedObjects,
    TrackedObjects,
    TrafficLightStates,
    Trajectory,
    TrajectoryPoint,
    VehicleState,
)
from autocar_plan import make_planner
from autocar_plan.simple_planner import DT, load_stop_lines

DEFAULT_MAP_DIR = Path(__file__).resolve().parents[4] / "maps" / "figure8_v0"
DEFAULT_MAP_PATH = DEFAULT_MAP_DIR / "centerline.csv"
DEFAULT_STOP_LINES_PATH = DEFAULT_MAP_DIR / "stop_lines.csv"


def _quat_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _load_centerline(path: Path) -> NDArray[np.float64]:
    with open(path, newline="") as f:
        pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
    if len(pts) < 2:
        raise ValueError(f"{path}: centerline needs at least 2 points")
    return np.asarray(pts, dtype=np.float64)


class PlanNode(Node):
    def __init__(self) -> None:
        super().__init__("plan_node")
        self.declare_parameter("mode", "centerline")
        self.declare_parameter("v_cruise_mps", 5.0)
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("lanelet_id", 1)
        self.declare_parameter("stale_s", 0.5)
        self.declare_parameter("map_path", str(DEFAULT_MAP_PATH))
        self.declare_parameter("stop_lines_path", str(DEFAULT_STOP_LINES_PATH))

        self._mode = str(self.get_parameter("mode").value)
        v_cruise = float(self.get_parameter("v_cruise_mps").value)
        rate_hz = float(self.get_parameter("rate_hz").value)
        lanelet_id = int(self.get_parameter("lanelet_id").value)
        self._stale_s = float(self.get_parameter("stale_s").value)
        map_path = Path(str(self.get_parameter("map_path").value))
        stop_lines_raw = str(self.get_parameter("stop_lines_path").value)

        lane_xy = _load_centerline(map_path)
        stop_lines = None
        if stop_lines_raw:
            sl_path = Path(stop_lines_raw)
            if sl_path.is_file():
                stop_lines = load_stop_lines(sl_path)

        self._planner = make_planner(
            self._mode, lane_xy, lanelet_id, v_cruise, stop_lines=stop_lines
        )

        self._pose: tuple[float, float, float] | None = None
        self._pose_at: float | None = None
        self._v: float = 0.0
        self._state_at: float | None = None
        self._tracked: dict = {"objects": []}
        self._occ: object | None = None
        self._predicted: object | None = None
        self._lights: dict = {"lights": []}
        self._last_ok_stamp: float = 0.0
        self._last_now: float = -math.inf

        self._jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=lambda _jump: self.reset(),
        )

        self._traj_pub = self.create_publisher(Trajectory, "/brains/a/trajectory", 10)
        self._health_pub = self.create_publisher(BrainHealth, "/brains/a/health", 10)

        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", self._on_pose, 10)
        self.create_subscription(VehicleState, "/vehicle/state", self._on_state, 10)
        self.create_subscription(TrackedObjects, "/perception/tracked_objects", self._on_tracked, 10)
        self.create_subscription(OccupancySlice, "/perception/occupancy_slice", self._on_occ, 10)
        self.create_subscription(PredictedObjects, "/perception/predicted_objects", self._on_predicted, 10)
        self.create_subscription(TrafficLightStates, "/map/lights", self._on_lights, 10)

        self.create_timer(1.0 / max(rate_hz, 1e-3), self._tick)

    def _now(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_now:
            self.reset()
        self._last_now = now
        return now

    def reset(self) -> None:
        """Clear cached sensor inputs and planner station on backward clock jump."""
        self._pose = None
        self._pose_at = None
        self._v = 0.0
        self._state_at = None
        self._tracked = {"objects": []}
        self._occ = None
        self._predicted = None
        self._lights = {"lights": []}
        self._last_now = -math.inf
        self._planner.idx = None
        if hasattr(self._planner, "degraded"):
            self._planner.degraded = False

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._pose = (float(p.x), float(p.y), _quat_yaw(float(q.x), float(q.y), float(q.z), float(q.w)))
        self._pose_at = self._now()

    def _on_state(self, msg: VehicleState) -> None:
        self._v = float(msg.v_mps)
        self._state_at = self._now()

    def _on_tracked(self, msg: TrackedObjects) -> None:
        objs = []
        for o in msg.objects:
            objs.append({
                "classification": int(o.classification),
                "pose": (float(o.pose.position.x), float(o.pose.position.y)),
                "twist": (float(o.twist.linear.x), float(o.twist.linear.y)),
            })
        self._tracked = {"objects": objs}

    def _on_occ(self, msg: OccupancySlice) -> None:
        self._occ = msg

    def _on_predicted(self, msg: PredictedObjects) -> None:
        self._predicted = msg

    def _on_lights(self, msg: TrafficLightStates) -> None:
        self._lights = {
            "lights": [
                {"lanelet_id": int(lt.lanelet_id), "light_state": int(lt.light_state)}
                for lt in msg.lights
            ]
        }

    def _fresh(self, received_at: float | None, now: float) -> bool:
        return received_at is not None and 0.0 <= now - received_at <= self._stale_s

    def _to_trajectory_msg(self, arr: NDArray[np.float64], pose: tuple[float, float, float], stamp) -> Trajectory:
        ex, ey, eyaw = pose
        ce, se = math.cos(eyaw), math.sin(eyaw)
        n = len(arr)
        msg = Trajectory()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.source = "A"
        msg.reasoning = ""
        msg.nav_text = ""
        pts = []
        for k in range(n):
            t_k, x_k, y_k, yaw_k, v_k = (float(arr[k, j]) for j in range(5))
            dx, dy = x_k - ex, y_k - ey
            x_ego = ce * dx + se * dy
            y_ego = -se * dx + ce * dy
            yaw_ego = wrap(yaw_k - eyaw)
            if k + 1 < n:
                a_k = (float(arr[k + 1, 4]) - v_k) / DT
                ds = math.hypot(float(arr[k + 1, 1]) - x_k, float(arr[k + 1, 2]) - y_k)
                dyaw = wrap(float(arr[k + 1, 3]) - yaw_k)
                kappa_k = dyaw / ds if ds > 1e-6 else 0.0
            else:
                a_k = 0.0
                kappa_k = 0.0
            pt = TrajectoryPoint()
            pt.t = t_k
            pt.pose_map.position.x = x_k
            pt.pose_map.position.y = y_k
            pt.pose_map.position.z = 0.0
            pt.pose_map.orientation.x = 0.0
            pt.pose_map.orientation.y = 0.0
            pt.pose_map.orientation.z = math.sin(0.5 * yaw_k)
            pt.pose_map.orientation.w = math.cos(0.5 * yaw_k)
            pt.x_ego = float(x_ego)
            pt.y_ego = float(y_ego)
            pt.z_ego = 0.0
            pt.yaw_ego = float(yaw_ego)
            pt.v = v_k
            pt.a = float(a_k)
            pt.kappa = float(kappa_k)
            pts.append(pt)
        msg.points = pts
        return msg

    def _publish_health(self, stamp, *, ok: bool, degraded: bool, last_ms: float, note: str) -> None:
        h = BrainHealth()
        h.header.stamp = stamp
        h.brain = "A"
        h.ok = bool(ok)
        h.degraded = bool(degraded)
        h.last_ok_stamp = float(self._last_ok_stamp)
        h.last_ms = float(last_ms)
        h.engine_sha256 = ""
        h.note = note
        self._health_pub.publish(h)

    def _tick(self) -> None:
        t0 = time.perf_counter()
        now = self._now()
        stamp = self.get_clock().now().to_msg()
        pose_ok = self._pose is not None and self._fresh(self._pose_at, now)
        state_ok = self._fresh(self._state_at, now)
        if not pose_ok or not state_ok:
            note = "missing_or_stale_pose" if not pose_ok else "missing_or_stale_state"
            self._publish_health(
                stamp, ok=False, degraded=True, last_ms=(time.perf_counter() - t0) * 1e3, note=note
            )
            return

        if self._mode == "lattice":
            arr = self._planner.step(
                self._pose, self._tracked, self._lights, occ=self._occ, predicted=self._predicted
            )
            planner_degraded = bool(self._planner.degraded)
        else:
            arr = self._planner.step(self._pose, self._tracked, self._lights)
            planner_degraded = False

        self._traj_pub.publish(self._to_trajectory_msg(arr, self._pose, stamp))
        self._last_ok_stamp = now
        self._publish_health(
            stamp,
            ok=True,
            degraded=planner_degraded,
            last_ms=(time.perf_counter() - t0) * 1e3,
            note="no_feasible_candidate" if planner_degraded else self._mode,
        )


def main() -> None:
    rclpy.init()
    node = PlanNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
