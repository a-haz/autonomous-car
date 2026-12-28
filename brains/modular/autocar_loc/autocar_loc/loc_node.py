"""Always-on localization ROS 2 node wrapping EkfLoc and GtInsStub."""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Callable

import rclpy
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node

from autocar_loc.ekf import EkfLoc
from autocar_loc.gt_ins import GtInsStub
from autocar_loc.pose import (
    FRAME_ID,
    ODOM_TOPIC,
    POSE_TOPIC,
    RATE_HZ,
    T_ABS_STALE_S,
    UNHEALTHY_HOLD_S,
    UNHEALTHY_SIM_M,
    HealthMonitor,
    PoseEstimate,
)

IMU_TOPIC = "/sensors/imu"
GNSS_TOPIC = "/sensors/gnss"
WHEEL_ODOM_TOPIC = "/vehicle/wheel_odom"
SUPERVISOR_HOLD_SERVICE = "/supervisor/hold"
VALID_BACKENDS = ("ekf", "gt")
EARTH_RADIUS_M = 6_378_137.0


class _FallbackMsg:
    """Lightweight placeholder when an optional ROS message package is absent."""

    def __init__(self, **kw: object) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


def _import_msg(pkg: str, name: str) -> type:
    try:
        mod = __import__(f"{pkg}.msg", fromlist=[name])
        return getattr(mod, name)
    except (ImportError, AttributeError):
        return type(name, (_FallbackMsg,), {})


def _import_srv(pkg: str, name: str) -> type:
    try:
        mod = __import__(f"{pkg}.srv", fromlist=[name])
        return getattr(mod, name)
    except (ImportError, AttributeError):
        cls = type(name, (_FallbackMsg,), {})
        cls.Request = type("Request", (_FallbackMsg,), {})
        return cls


PoseWithCovarianceStamped = _import_msg("geometry_msgs", "PoseWithCovarianceStamped")
Odometry = _import_msg("nav_msgs", "Odometry")
Imu = _import_msg("sensor_msgs", "Imu")
NavSatFix = _import_msg("sensor_msgs", "NavSatFix")
Trigger = _import_srv("std_srvs", "Trigger")


def _yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _quat_to_yaw(q: object) -> float:
    x = float(getattr(q, "x", 0.0))
    y = float(getattr(q, "y", 0.0))
    z = float(getattr(q, "z", 0.0))
    w = float(getattr(q, "w", 1.0))
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def _stamp_from_ns(ns: int) -> SimpleNamespace:
    return SimpleNamespace(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def _assign_stamp(header: object, ns: int) -> None:
    if hasattr(header, "stamp") and hasattr(header.stamp, "sec"):
        header.stamp.sec = int(ns // 1_000_000_000)
        header.stamp.nanosec = int(ns % 1_000_000_000)
    else:
        header.stamp = _stamp_from_ns(ns)


def _make_header(stamp_ns: int, frame_id: str) -> SimpleNamespace:
    return SimpleNamespace(stamp=_stamp_from_ns(stamp_ns), frame_id=frame_id)


def _build_pose_msg(est: PoseEstimate, frame_id: str) -> object:
    qx, qy, qz, qw = _yaw_to_quat(est.theta)
    cov = [float(v) for v in est.cov.reshape(36)]
    msg = PoseWithCovarianceStamped()
    if hasattr(msg, "header") and hasattr(msg.header, "frame_id"):
        _assign_stamp(msg.header, est.stamp_ns)
        msg.header.frame_id = frame_id
    else:
        msg.header = _make_header(est.stamp_ns, frame_id)
    if hasattr(msg, "pose") and hasattr(msg.pose, "pose"):
        msg.pose.pose.position.x = float(est.x)
        msg.pose.pose.position.y = float(est.y)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        msg.pose.covariance = cov
    else:
        msg.pose = SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=float(est.x), y=float(est.y), z=0.0),
                orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
            ),
            covariance=cov,
        )
    return msg


def _build_odom_msg(est: PoseEstimate, frame_id: str, child_frame_id: str) -> object:
    qx, qy, qz, qw = _yaw_to_quat(est.theta)
    cov = [float(v) for v in est.cov.reshape(36)]
    twist_cov = [0.0] * 36
    twist_cov[0] = float(est.var_v)
    msg = Odometry()
    if hasattr(msg, "header") and hasattr(msg.header, "frame_id"):
        _assign_stamp(msg.header, est.stamp_ns)
        msg.header.frame_id = frame_id
    else:
        msg.header = _make_header(est.stamp_ns, frame_id)
    msg.child_frame_id = child_frame_id
    if hasattr(msg, "pose") and hasattr(msg.pose, "pose"):
        msg.pose.pose.position.x = float(est.x)
        msg.pose.pose.position.y = float(est.y)
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        msg.pose.covariance = cov
    else:
        msg.pose = SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=float(est.x), y=float(est.y), z=0.0),
                orientation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
            ),
            covariance=cov,
        )
    if hasattr(msg, "twist") and hasattr(msg.twist, "twist"):
        msg.twist.twist.linear.x = float(est.v)
        msg.twist.twist.linear.y = 0.0
        msg.twist.twist.linear.z = 0.0
        msg.twist.covariance = twist_cov
    else:
        msg.twist = SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=float(est.v), y=0.0, z=0.0),
                angular=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            ),
            covariance=twist_cov,
        )
    return msg


def _gnss_to_xy(lat_deg: float, lon_deg: float, origin_lat_deg: float, origin_lon_deg: float) -> tuple[float, float]:
    x = math.radians(lon_deg - origin_lon_deg) * EARTH_RADIUS_M * math.cos(math.radians(origin_lat_deg))
    y = math.radians(lat_deg - origin_lat_deg) * EARTH_RADIUS_M
    return (x, y)


def _xy_to_gnss(x_m: float, y_m: float, origin_lat_deg: float, origin_lon_deg: float) -> tuple[float, float]:
    lat_deg = origin_lat_deg + math.degrees(y_m / EARTH_RADIUS_M)
    cos_lat = math.cos(math.radians(origin_lat_deg))
    if abs(cos_lat) < 1e-12:
        raise ValueError(f"origin_lat_deg too close to pole: {origin_lat_deg}")
    lon_deg = origin_lon_deg + math.degrees(x_m / (EARTH_RADIUS_M * cos_lat))
    return (lat_deg, lon_deg)


def _parse_origin_param(lat_raw: object, lon_raw: object) -> tuple[bool, float, float]:
    def _is_unset(v: object) -> bool:
        if v is None:
            return True
        if isinstance(v, bool):
            raise ValueError(f"origin parameter must be numeric, not bool: {v!r}")
        if isinstance(v, (int, float)):
            return math.isnan(float(v))
        raise ValueError(f"origin parameter must be numeric, got {v!r}")

    lat_unset = _is_unset(lat_raw)
    lon_unset = _is_unset(lon_raw)
    if lat_unset and lon_unset:
        return (False, float("nan"), float("nan"))
    if lat_unset != lon_unset:
        raise ValueError("origin_lat_deg and origin_lon_deg must both be set or both unset")

    lat = float(lat_raw)
    lon = float(lon_raw)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError(f"origin coordinates must be finite, got ({lat_raw!r}, {lon_raw!r})")
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"origin_lat_deg out of range [-90, 90]: {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"origin_lon_deg out of range [-180, 180]: {lon}")
    return (True, lat, lon)


def _noop_gt() -> tuple[float, float, float, float]:
    return (0.0, 0.0, 0.0, 0.0)


class LocNode(Node):
    """Always-on 50 Hz localization node supporting EKF and GT/INS backends."""

    def __init__(self, *, gt_fn: Callable[[], tuple[float, float, float, float]] | None = None) -> None:
        super().__init__("loc_node")
        self.declare_parameter("backend", "ekf")
        self.declare_parameter("rate_hz", RATE_HZ)
        self.declare_parameter("frame_id", FRAME_ID)
        self.declare_parameter("child_frame_id", "base_link")
        self.declare_parameter("unhealthy_m", UNHEALTHY_SIM_M)
        self.declare_parameter("unhealthy_hold_s", UNHEALTHY_HOLD_S)
        self.declare_parameter("t_abs_stale_s", T_ABS_STALE_S)
        self.declare_parameter("origin_lat_deg", float("nan"))
        self.declare_parameter("origin_lon_deg", float("nan"))

        self._backend = str(self.get_parameter("backend").value).strip().lower()
        if self._backend not in VALID_BACKENDS:
            raise ValueError(f"unsupported backend {self._backend!r}; expected one of {VALID_BACKENDS}")

        self._rate_hz = float(self.get_parameter("rate_hz").value)
        if self._rate_hz <= 0.0:
            raise ValueError(f"rate_hz must be positive, got {self._rate_hz}")
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._child_frame_id = str(self.get_parameter("child_frame_id").value)
        self._unhealthy_m = float(self.get_parameter("unhealthy_m").value)
        self._unhealthy_hold_s = float(self.get_parameter("unhealthy_hold_s").value)
        self._t_abs_stale_s = float(self.get_parameter("t_abs_stale_s").value)
        self._origin_configured, self._origin_lat_deg, self._origin_lon_deg = _parse_origin_param(
            self.get_parameter("origin_lat_deg").value,
            self.get_parameter("origin_lon_deg").value,
        )
        self._warned_missing_origin = False
        self._external_gt_fn = gt_fn

        self._ekf: EkfLoc | None = None
        self._gt_stub: GtInsStub | None = None
        self._health: HealthMonitor
        self._gyro_z: float | None = None
        self._accel_x: float | None = None
        self._odom_v: float | None = None
        self._odom_yaw: float = 0.0
        self._odom_gt: tuple[float, float, float, float] | None = None
        self._pending_gnss_xy: tuple[float, float] | None = None
        self._hold_sent: bool = False
        self._last_estimate: PoseEstimate | None = None

        self._reset_state()

        self._pose_pub = self.create_publisher(PoseWithCovarianceStamped, POSE_TOPIC, 10)
        self._odom_pub = self.create_publisher(Odometry, ODOM_TOPIC, 10)
        self._hold_client = (
            self.create_client(Trigger, SUPERVISOR_HOLD_SERVICE)
            if hasattr(self, "create_client")
            else None
        )

        self.create_subscription(Imu, IMU_TOPIC, self._on_imu, 10)
        self.create_subscription(NavSatFix, GNSS_TOPIC, self._on_gnss, 10)
        self.create_subscription(Odometry, WHEEL_ODOM_TOPIC, self._on_wheel_odom, 10)
        self.create_timer(1.0 / self._rate_hz, self._tick)

        self._jump_handler = self.get_clock().create_jump_callback(
            JumpThreshold(
                min_forward=None,
                min_backward=Duration(nanoseconds=-1),
                on_clock_change=False,
            ),
            pre_callback=None,
            post_callback=self._on_clock_jump,
        )

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def healthy(self) -> bool:
        return self._healthy

    @property
    def hold_required(self) -> bool:
        return self._health.hold_required

    @property
    def last_estimate(self) -> PoseEstimate | None:
        return self._last_estimate

    @property
    def ekf(self) -> EkfLoc | None:
        return self._ekf

    def _reset_state(self) -> None:
        self._gyro_z = None
        self._accel_x = None
        self._odom_v = None
        self._odom_yaw = 0.0
        self._odom_gt = None
        self._pending_gnss_xy = None
        self._hold_sent = False
        self._last_estimate = None
        self._healthy = False
        self._warned_missing_origin = False
        self._health = HealthMonitor(
            bar_m=self._unhealthy_m,
            hold_s=self._unhealthy_hold_s,
            t_abs_stale_s=self._t_abs_stale_s,
        )
        if self._backend == "ekf":
            self._ekf = EkfLoc(_noop_gt)
            self._gt_stub = None
        else:
            self._ekf = None
            self._gt_stub = GtInsStub(self._read_gt_pose)

    def _read_gt_pose(self) -> tuple[float, float, float, float]:
        if self._external_gt_fn is not None:
            return self._external_gt_fn()
        assert self._odom_gt is not None
        return self._odom_gt

    def _on_clock_jump(self, _jump: object) -> None:
        self._reset_state()

    def _on_imu(self, msg: object) -> None:
        ang = getattr(msg, "angular_velocity", None)
        acc = getattr(msg, "linear_acceleration", None)
        if ang is not None:
            gz = float(getattr(ang, "z", 0.0))
            if math.isfinite(gz):
                self._gyro_z = gz
        if acc is not None:
            ax = float(getattr(acc, "x", 0.0))
            if math.isfinite(ax):
                self._accel_x = ax

    def _on_gnss(self, msg: object) -> None:
        if not self._origin_configured:
            if not self._warned_missing_origin:
                self._warned_missing_origin = True
                if hasattr(self, "get_logger"):
                    self.get_logger().warning(
                        "GNSS fix rejected: origin_lat_deg and origin_lon_deg are not configured"
                    )
            return
        status = getattr(msg, "status", None)
        if status is not None and int(getattr(status, "status", 0)) < 0:
            return
        lat = float(getattr(msg, "latitude", float("nan")))
        lon = float(getattr(msg, "longitude", float("nan")))
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return
        self._pending_gnss_xy = _gnss_to_xy(lat, lon, self._origin_lat_deg, self._origin_lon_deg)

    def _on_wheel_odom(self, msg: object) -> None:
        twist = getattr(msg, "twist", None)
        inner_twist = getattr(twist, "twist", twist)
        linear = getattr(inner_twist, "linear", None)
        if linear is not None:
            vx = float(getattr(linear, "x", 0.0))
            if math.isfinite(vx):
                self._odom_v = vx

        pose = getattr(msg, "pose", None)
        inner_pose = getattr(pose, "pose", pose)
        pos = getattr(inner_pose, "position", None)
        ori = getattr(inner_pose, "orientation", None)
        if ori is not None:
            yaw = _quat_to_yaw(ori)
            if math.isfinite(yaw):
                self._odom_yaw = yaw
        if pos is not None:
            px = float(getattr(pos, "x", float("nan")))
            py = float(getattr(pos, "y", float("nan")))
            if math.isfinite(px) and math.isfinite(py):
                v = 0.0 if self._odom_v is None else self._odom_v
                self._odom_gt = (px, py, self._odom_yaw, v)

    def _request_supervisor_hold(self) -> None:
        if self._hold_client is None:
            return
        req = Trigger.Request() if hasattr(Trigger, "Request") else Trigger()
        self._hold_client.call_async(req)

    def _tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        est: PoseEstimate | None
        if self._backend == "ekf":
            assert self._ekf is not None
            gnss_xy = self._pending_gnss_xy
            self._pending_gnss_xy = None
            est = self._ekf.step_sensors(
                now_ns,
                gyro_z=self._gyro_z,
                accel_x=self._accel_x,
                odom_v=self._odom_v,
                gnss_xy=gnss_xy,
                init_yaw=self._odom_yaw,
            )
        else:
            assert self._gt_stub is not None
            if self._external_gt_fn is None and self._odom_gt is None:
                est = None
            else:
                est = self._gt_stub.estimate(now_ns)

        if est is None:
            return

        self._last_estimate = est
        self._healthy = self._health.update(est)
        if self._health.hold_required and not self._hold_sent:
            self._hold_sent = True
            self._request_supervisor_hold()
        elif not self._health.hold_required:
            self._hold_sent = False

        self._pose_pub.publish(_build_pose_msg(est, self._frame_id))
        self._odom_pub.publish(_build_odom_msg(est, self._frame_id, self._child_frame_id))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LocNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
