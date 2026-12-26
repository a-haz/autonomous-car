"""Brain C ROS 2 adapter node (PR-10).

vehicle.launch.py starts this node for active_brain C with backend "stub".

Subscribes to /localization/pose, /vehicle/state, and the four Alpamayo 1
cameras (/sensors/camera/{wide,long,sl,sr}/image). Buffers the latest 16
ego-history (x, y, yaw) waypoints from fresh poses, runs AlpamayoAdapter.infer
at rate_hz (default 10 Hz), and publishes the 64 x 0.1 s Trajectory on
/brains/c/trajectory and BrainHealth on /brains/c/health. Never publishes
/vehicle/command.

Missing or stale cameras become black frames inside AlpamayoAdapter with
BrainHealth.degraded=True. Missing/stale pose or vehicle state, or fewer than
16 buffered ego-history samples, publishes BrainHealth(ok=False, degraded=True)
and suppresses trajectory publication. A backward clock jump clears cached
inputs and the ego-history ring buffer.
"""
from __future__ import annotations

from collections import deque
from functools import partial
import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node

from autocar_alpamayo_stub.stub import CAMERAS, HIST_N, N, AlpamayoAdapter, wrap
from autocar_msgs.msg import BrainHealth, Trajectory, TrajectoryPoint, VehicleState

STALE_S = 0.08  # D31
CAM_STALE_S = 0.5  # 10-20 Hz cameras
REASONING_MAX_BYTES = 4096
STAMP_EPS_S = 1e-6


class _SensorImage:
    """Placeholder subscription type when sensor_msgs is not installed."""


def _image_type():
    try:
        from sensor_msgs.msg import Image
        return Image
    except ImportError:
        return _SensorImage


def _quat_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


class AdapterNode(Node):
    def __init__(self) -> None:
        super().__init__("adapter_node")
        self.declare_parameter("backend", "stub")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("stale_s", STALE_S)
        self.declare_parameter("cam_stale_s", CAM_STALE_S)
        self.declare_parameter("reasoning_max_bytes", REASONING_MAX_BYTES)

        self._backend = str(self.get_parameter("backend").value)
        self._adapter = AlpamayoAdapter(backend=self._backend)
        rate_hz = float(self.get_parameter("rate_hz").value)
        self._stale_s = float(self.get_parameter("stale_s").value)
        self._cam_stale_s = float(self.get_parameter("cam_stale_s").value)
        self._reasoning_max_bytes = int(self.get_parameter("reasoning_max_bytes").value)

        self._last_ok_stamp = 0.0
        self._last_now = -math.inf
        self._hist: deque[tuple[float, float, float]] = deque(maxlen=HIST_N)
        self._cams: dict[str, tuple[float, bytes]] = {}
        self._pose: tuple[float, float, float] | None = None
        self._pose_at: float | None = None
        self._v: float | None = None
        self._state_at: float | None = None

        self._jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=lambda _jump: self.reset(),
        )
        self._traj_pub = self.create_publisher(Trajectory, "/brains/c/trajectory", 10)
        self._health_pub = self.create_publisher(BrainHealth, "/brains/c/health", 10)

        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", self._on_pose, 10)
        self.create_subscription(VehicleState, "/vehicle/state", self._on_state, 10)
        img_type = _image_type()
        for cam in CAMERAS:
            self.create_subscription(img_type, f"/sensors/camera/{cam}/image", partial(self._on_cam, cam), 10)

        self.create_timer(1.0 / max(rate_hz, 1e-3), self._tick)

    def _now(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_now:  # e.g. a system clock step, which rcl does not report
            self.reset()
        self._last_now = now
        return now

    def reset(self) -> None:
        """Clear cached inputs and ego-history buffer (backward clock jump or new episode)."""
        self._hist.clear()
        self._cams.clear()
        self._pose = None
        self._pose_at = None
        self._v = None
        self._state_at = None
        self._last_now = -math.inf

    def _on_pose(self, msg: PoseWithCovarianceStamped) -> None:
        now = self._now()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        pose = (float(p.x), float(p.y), _quat_yaw(q))
        self._pose = pose
        self._pose_at = now
        self._hist.append(pose)

    def _on_state(self, msg: VehicleState) -> None:
        self._v = float(msg.v_mps)
        self._state_at = self._now()

    def _on_cam(self, cam: str, msg) -> None:
        now = self._now()
        data = bytes(msg.data) if hasattr(msg, "data") else b""
        self._cams[cam] = (now, data)

    @staticmethod
    def _fresh(t: float | None, now: float, limit: float) -> bool:
        return t is not None and abs(now - t) <= limit + STAMP_EPS_S

    def _publish_health(self, stamp, *, ok: bool, degraded: bool, note: str) -> None:
        h = BrainHealth()
        h.header.stamp = stamp
        h.brain = "C"
        h.ok = bool(ok)
        h.degraded = bool(degraded)
        h.last_ok_stamp = float(self._last_ok_stamp)
        h.last_ms = 0.0
        h.engine_sha256 = ""
        h.note = note
        self._health_pub.publish(h)

    def _to_trajectory_msg(self, out: dict, pose: tuple[float, float, float], stamp) -> Trajectory:
        ex, ey, eyaw = pose
        ce, se = math.cos(eyaw), math.sin(eyaw)
        msg = Trajectory()
        msg.header.stamp = stamp
        msg.header.frame_id = str(out["frame_id"])
        msg.source = str(out["source"])
        msg.reasoning = _truncate_utf8(str(out["reasoning"]), self._reasoning_max_bytes)
        msg.nav_text = ""
        pts = []
        for p in out["points"][:N]:
            xe = float(p["x_ego"])
            ye = float(p["y_ego"])
            ze = float(p["z_ego"])
            yawe = float(p["yaw_ego"])
            xm = ex + ce * xe - se * ye
            ym = ey + se * xe + ce * ye
            yawm = wrap(eyaw + yawe)
            pt = TrajectoryPoint()
            pt.t = float(p["t"])
            pt.pose_map.position.x = xm
            pt.pose_map.position.y = ym
            pt.pose_map.position.z = ze
            pt.pose_map.orientation.x = 0.0
            pt.pose_map.orientation.y = 0.0
            pt.pose_map.orientation.z = math.sin(0.5 * yawm)
            pt.pose_map.orientation.w = math.cos(0.5 * yawm)
            pt.x_ego = xe
            pt.y_ego = ye
            pt.z_ego = ze
            pt.yaw_ego = yawe
            pt.v = float(p["v"])
            pt.a = float(p["a"])
            pt.kappa = float(p["kappa"])
            pts.append(pt)
        msg.points = pts
        return msg

    def _tick(self) -> None:
        now = self._now()
        stamp = self.get_clock().now().to_msg()
        if self._pose is None or not self._fresh(self._pose_at, now, self._stale_s):
            self._publish_health(stamp, ok=False, degraded=True, note="missing_or_stale_pose")
            return
        if self._v is None or not self._fresh(self._state_at, now, self._stale_s):
            self._publish_health(stamp, ok=False, degraded=True, note="missing_or_stale_state")
            return
        if len(self._hist) < HIST_N:
            self._publish_health(stamp, ok=False, degraded=True, note=f"warming_up:{len(self._hist)}/{HIST_N}")
            return

        images: dict[str, bytes | None] = {}
        for cam in CAMERAS:
            entry = self._cams.get(cam)
            if entry is not None and self._fresh(entry[0], now, self._cam_stale_s):
                images[cam] = entry[1]
            else:
                images[cam] = None

        out = self._adapter.infer(images, list(self._hist), self._v, now)
        self._traj_pub.publish(self._to_trajectory_msg(out, self._pose, stamp))
        self._last_ok_stamp = now
        degraded = bool(out["degraded"])
        missing = out.get("missing_cameras", [])
        note = f"missing_cameras:{','.join(missing)}" if degraded else self._backend
        self._publish_health(stamp, ok=True, degraded=degraded, note=note)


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
