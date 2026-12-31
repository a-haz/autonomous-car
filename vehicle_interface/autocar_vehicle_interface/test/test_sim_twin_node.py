"""SimTwinNode host contract tests, and the sim launch chain without ROS.

The rclpy stand-in in tests/conftest.py replaces ROS transport only. In the
chain tests a scripted command sequence goes to SimTwinNode as VehicleCommand
messages. The Odometry messages it publishes go unchanged to the real
SimGnssNode and LocNode, and LocNode runs its own conversion,
EkfLoc.step_sensors and HealthMonitor. DDS, executors, timers and message
serialization are not reached here.

The runs marked with an IMU get one made up from the twin's true motion with the
noise documented in autocar_loc.ekf, the same way test_sim_gnss_node does. The
runs without one show what loc does when /sensors/imu is silent, as it was in
sim.launch.py before sim_imu_node. test_sim_imu_node.py has the same runs with
that node.

Bounds, written before measuring:
- Pose round trip through Odometry: x and y equal, yaw within 1e-12 rad.
- With the IMU, on the figure-8 with a 2 s dropout or a 2 s 5 m jump, seeds 0 to
  2: _check_fault of test_sim_gnss_node, unchanged (RMS 0.30 m, maximum 1.0 m,
  the same settling windows and the same health timing).
- Without the IMU, on a straight run from standstill: the same RMS and maximum,
  always healthy. Measured: the RMS bound is missed on all three seeds. The
  filter takes the missing accelerometer as zero acceleration, so its speed lags
  the 1 m/s^2 ramp and the position error decays slowly. Kept with the bounds
  unchanged as a strict xfail.
- Without the IMU, on the figure-8: expected to break the 1.0 m bound and end in
  a supervisor HOLD on every seed. Measured: seeds 0 and 2 do, seed 1 stays at
  0.97 m but over the RMS bound.

Changed after measuring: the figure-8 runs without the IMU were moved to the same
strict xfail, the HOLD check became "HOLD is requested exactly when the 1.0 m
bound is broken", and the standstill run was added, with the same bounds.
"""
from __future__ import annotations

import csv
import math
import sys

import numpy as np
import pytest
from autocar_ctrl.bicycle import L_TWIN, BicycleState, step, wrap
from autocar_loc.ekf import GYRO_BIAS_TRUE, SIGMA_ACCEL, SIGMA_GYRO
from autocar_loc.pose import COV_UNUSED
from tests.conftest import ros  # noqa: F401
from test_sim_gnss_node import (CENTERLINE, DT, EXCURSION_BAR_M, FAULT_S, GNSS_NODE, GNSS_TOPIC, HOLD_SERVICE,
                                IMU_TOPIC, LOC_NODE, ORIGIN_PARAMS, RMS_BAR_M, ROOT, SEEDS, SETTLE_S, T_END, T_FAULT,
                                V_MPS, WHEEL_ODOM_TOPIC, _check_fault, _int, _is_float, _Typed)

TWIN_NODE = ("autocar_vehicle_interface.sim_twin_node", "SimTwinNode")
COMMAND_TOPIC = "/vehicle/command"
YAW_TOL_RAD = 1e-12
ACCEL_MPS2 = 1.0


def _command(ros, steer: float, accel: float, **extra: object):
    return ros.Msg(steering_tire_angle_rad=steer, accel_mps2=accel, **extra)


def _typed(name: str, fields: dict[str, object]) -> type:
    """A message class whose nested fields only take their own type, as in generated messages."""
    made = {}
    for field, kind in fields.items():
        made[field] = ((lambda v, k=kind: isinstance(v, k)), kind) if isinstance(kind, type) else kind
    return type(name, (_Typed,), {"FIELDS": made})


_F64 = (_is_float, 0.0)
_STR = (lambda v: isinstance(v, str), "")
_COV = (lambda v: len(v) == 36 and all(map(_is_float, v)), lambda: [0.0] * 36)
_XYZ = {"x": _F64, "y": _F64, "z": _F64}
_Time = _typed("Time", {"sec": (_int(-(2**31), 2**31 - 1), 0), "nanosec": (_int(0, 2**32 - 1), 0)})
_Pose = _typed("Pose", {"position": _typed("Point", _XYZ),
                        "orientation": _typed("Quaternion", {**_XYZ, "w": (_is_float, 1.0)})})
_Twist = _typed("Twist", {"linear": _typed("Vector3", _XYZ), "angular": _typed("Vector3", _XYZ)})
_Odometry = _typed("Odometry", {
    "header": _typed("Header", {"stamp": _Time, "frame_id": _STR}),
    "child_frame_id": _STR,
    "pose": _typed("PoseWithCovariance", {"pose": _Pose, "covariance": _COV}),
    "twist": _typed("TwistWithCovariance", {"twist": _Twist, "covariance": _COV}),
})


def test_message_fields_are_valid_for_a_typed_odometry(ros, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules["nav_msgs.msg"], "Odometry", _Odometry, raising=False)
    node = ros.make(*TWIN_NODE, start_x_m=3.0, start_y_m=-4.0, start_yaw_rad=0.5, start_v_mps=2.0)
    ros.deliver(node, COMMAND_TOPIC, _command(ros, 0.2, 0.0))
    ros.spin_once(node, 12.34)
    msg = ros.last(node, WHEEL_ODOM_TOPIC)
    assert isinstance(msg, _Odometry)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (12, 340_000_000)
    assert (msg.header.frame_id, msg.child_frame_id) == ("map", "base_link")
    p, q, tw = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
    assert (p.x, p.y, p.z) == (3.0, -4.0, 0.0)
    assert (q.x, q.y, q.z, q.w) == (0.0, 0.0, math.sin(0.25), math.cos(0.25))
    assert (tw.linear.x, tw.linear.y, tw.linear.z) == (2.0, 0.0, 0.0)
    assert (tw.angular.x, tw.angular.y, tw.angular.z) == (0.0, 0.0, 2.0 * math.tan(0.2) / L_TWIN)
    # Exact on x, y and yaw. The axes the planar model does not have are marked unused.
    assert [msg.pose.covariance[7 * i] for i in range(6)] == [0.0, 0.0, COV_UNUSED, COV_UNUSED, COV_UNUSED, 0.0]


def test_pose_round_trips_through_odometry_and_loc_node(ros) -> None:
    loc = ros.make(*LOC_NODE, backend="gt")
    worst = 0.0
    for i in range(400):
        yaw = -math.pi + 2.0 * math.pi * i / 400
        x, y, v = 90.0 * math.cos(1.7 * i), 40.0 * math.sin(0.9 * i), 0.025 * i
        twin = ros.make(*TWIN_NODE, start_x_m=x, start_y_m=y, start_yaw_rad=yaw, start_v_mps=v)
        ros.spin_once(twin, 1.0)
        ros.deliver(loc, WHEEL_ODOM_TOPIC, ros.last(twin, WHEEL_ODOM_TOPIC))
        ros.spin_once(loc, 1.0 + i * DT)
        est = loc.last_estimate
        assert (est.x, est.y, est.v) == (x, y, v)
        worst = max(worst, abs(math.remainder(est.theta - yaw, 2.0 * math.pi)))
    print(f"twin odometry round trip poses=400 max_yaw_err={worst:.3e} rad")
    assert worst < YAW_TOL_RAD


def test_node_applies_steer_and_accel_and_ignores_the_other_fields(ros) -> None:
    node = ros.make(*TWIN_NODE, start_v_mps=3.0)
    assert list(node.subs) == [COMMAND_TOPIC]
    assert list(node.sent) == [WHEEL_ODOM_TOPIC]
    ref = BicycleState(v=3.0)
    ros.spin_once(node, 1.0)
    for k in range(1, 101):
        steer, accel = 0.3 * math.sin(0.1 * k), -1.0 if k > 50 else 1.0
        ros.deliver(node, COMMAND_TOPIC, _command(ros, steer, accel, hold=k % 2 == 0, gear=2, speed_ref_mps=9.0))
        ros.spin_once(node, 1.0 + k * DT)
        ref = step(ref, steer, accel, DT)
        p, tw = ros.last(node, WHEEL_ODOM_TOPIC).pose.pose.position, ros.last(node, WHEEL_ODOM_TOPIC).twist.twist
        assert (p.x, p.y, tw.linear.x) == (ref.x, ref.y, ref.v)
    assert len(node.sent[WHEEL_ODOM_TOPIC]) == 101


def test_twin_stands_still_without_a_command_and_warns_once_on_a_bad_one(ros) -> None:
    node = ros.make(*TWIN_NODE)
    for k in range(20):
        ros.deliver(node, COMMAND_TOPIC, _command(ros, float("nan"), 1.0))
        ros.spin_once(node, k * DT)
    msgs = node.sent[WHEEL_ODOM_TOPIC]
    assert len(msgs) == 20
    assert all((m.pose.pose.position.x, m.twist.twist.linear.x) == (0.0, 0.0) for m in msgs)
    assert [lv for lv, _ in node.logs] == ["warning"]


@pytest.mark.parametrize("params,v_after", [({}, 7.0), ({"a_min_mps2": -6.0}, 4.0)])
def test_emergency_brake_needs_the_plant_limit_parameter(ros, params: dict, v_after: float) -> None:
    node = ros.make(*TWIN_NODE, start_v_mps=10.0, **params)
    ros.spin_once(node, 0.0)
    ros.deliver(node, COMMAND_TOPIC, _command(ros, 0.0, -6.0))
    for k in range(1, 51):
        ros.spin_once(node, k * DT)
    assert ros.last(node, WHEEL_ODOM_TOPIC).twist.twist.linear.x == pytest.approx(v_after, abs=1e-9)


def test_backward_clock_jump_restarts_the_twin(ros) -> None:
    node = ros.make(*TWIN_NODE, start_x_m=5.0, start_v_mps=4.0)
    ros.deliver(node, COMMAND_TOPIC, _command(ros, 0.1, 1.0))
    for k in range(50):
        ros.spin_once(node, 10.0 + k * DT)
    assert ros.last(node, WHEEL_ODOM_TOPIC).pose.pose.position.x > 8.0
    ros.rewind(node, 2.0)
    ros.spin_once(node, 2.02)
    msg = ros.last(node, WHEEL_ODOM_TOPIC)
    assert (msg.pose.pose.position.x, msg.twist.twist.linear.x) == (5.0, 4.0)
    ros.spin_once(node, 2.04)  # the old command is gone too
    assert ros.last(node, WHEEL_ODOM_TOPIC).twist.twist.linear.x == 4.0


def test_vehicle_launch_does_not_start_the_twin() -> None:
    text = (ROOT / "deploy" / "autocar_bringup" / "launch" / "vehicle.launch.py").read_text(encoding="utf-8")
    assert "sim_twin" not in text


def _script(figure8: bool) -> list[tuple[float, float]]:
    """From standstill to V_MPS, then constant speed. Steer from the curvature at the planned distance."""
    with CENTERLINE.open(encoding="utf-8") as f:
        cl = np.array([[float(r[k]) for k in ("x", "y", "curvature")] for r in csv.DictReader(f)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cl[:, 0]), np.diff(cl[:, 1])))])
    n_ramp = round(V_MPS / ACCEL_MPS2 / DT)
    out, dist = [], 0.0
    for k in range(round(T_END / DT)):
        kappa = float(np.interp(dist, s, cl[:, 2])) if figure8 else 0.0
        out.append((math.atan(L_TWIN * kappa), ACCEL_MPS2 if k < n_ramp else 0.0))
        dist += min(k * DT * ACCEL_MPS2, V_MPS) * DT
    return out


def _chain(ros, script: list[tuple[float, float]], seed: int, imu: bool, **fault: float) -> dict:
    """The three nodes of sim.launch.py at 50 Hz. Same record as _drive in test_sim_gnss_node."""
    twin = ros.make(*TWIN_NODE)
    gnss = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, seed=seed, **fault)
    loc = ros.make(*LOC_NODE, **ORIGIN_PARAMS)
    rng = np.random.default_rng(1000 + seed)
    ref = prev = BicycleState()
    rec: dict = {k: [] for k in ("t", "err", "healthy", "age", "acc", "rej", "hold")}
    for k, (steer, accel) in enumerate(script):
        t = k * DT
        ros.spin_once(twin, t)
        odom = ros.last(twin, WHEEL_ODOM_TOPIC)
        assert (odom.pose.pose.position.x, odom.pose.pose.position.y) == (ref.x, ref.y)
        n_sent = len(gnss.sent[GNSS_TOPIC])
        ros.spin_once(gnss, t)
        ros.deliver(gnss, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(loc, WHEEL_ODOM_TOPIC, odom)
        if imu:
            n = rng.standard_normal(2)
            gyro = wrap(ref.yaw - prev.yaw) / DT + GYRO_BIAS_TRUE + SIGMA_GYRO * n[0]
            acc = (ref.v - prev.v) / DT + SIGMA_ACCEL * n[1]
            ros.deliver(loc, IMU_TOPIC, ros.Msg(angular_velocity=ros.Msg(x=0.0, y=0.0, z=gyro),
                                                linear_acceleration=ros.Msg(x=acc, y=0.0, z=9.81)))
        for msg in gnss.sent[GNSS_TOPIC][n_sent:]:
            ros.deliver(loc, GNSS_TOPIC, msg)
        ros.spin_once(loc, t)
        est = loc.last_estimate
        rec["t"].append(t)
        rec["err"].append(math.hypot(est.x - ref.x, est.y - ref.y))
        rec["healthy"].append(loc.healthy)
        rec["age"].append(est.abs_age_s)
        rec["acc"].append(loc.ekf.n_fix_accepted)
        rec["rej"].append(loc.ekf.n_fix_rejected)
        rec["hold"].append(loc.hold_required)
        ros.deliver(twin, COMMAND_TOPIC, _command(ros, steer, accel))
        prev, ref = ref, step(ref, steer, accel, DT)
    out = {k: np.array(v) for k, v in rec.items()}
    out["n_fixes"] = len(gnss.sent[GNSS_TOPIC])
    out["hold_calls"] = len(loc.clients[HOLD_SERVICE])
    out["end_v"] = ref.v
    return out


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fault", [
    {"dropout_start_s": T_FAULT, "dropout_duration_s": FAULT_S},
    {"jump_start_s": T_FAULT, "jump_duration_s": FAULT_S, "jump_x_m": 3.0, "jump_y_m": 4.0},
], ids=["dropout", "jump"])
def test_figure8_with_a_test_imu_stays_near_ground_truth(ros, fault: dict, seed: int) -> None:
    r = _chain(ros, _script(figure8=True), seed, imu=True, **fault)
    assert r["end_v"] == pytest.approx(V_MPS)
    _check_fault(r, f"sim twin {next(iter(fault)).split('_')[0]} seed={seed}")


def _check_no_fault(r: dict, label: str) -> None:
    settled = r["t"] >= SETTLE_S
    rms = float(np.sqrt(np.mean(r["err"][settled] ** 2)))
    print(f"sim twin {label} rms={rms:.4f} m max_all={r['err'].max():.4f} m rejected={r['rej'][-1]} "
          f"healthy={r['healthy'].mean():.3f} hold_calls={r['hold_calls']}")
    assert rms < RMS_BAR_M
    assert r["err"].max() < EXCURSION_BAR_M
    assert r["healthy"].all() and not r["hold"].any()


@pytest.mark.parametrize("seed", SEEDS)
def test_standstill_without_imu_stays_near_ground_truth(ros, seed: int) -> None:
    r = _chain(ros, [(0.0, 0.0)] * round(T_END / DT), seed, imu=False)
    _check_no_fault(r, f"standstill, no IMU, seed={seed}")


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="without an IMU loc misses its bounds once the twin moves; test_sim_imu_node.py has these "
                          "runs with sim_imu_node")
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("figure8", [False, True], ids=["straight", "figure8"])
def test_driving_without_imu_stays_near_ground_truth(ros, figure8: bool, seed: int) -> None:
    r = _chain(ros, _script(figure8), seed, imu=False)
    _check_no_fault(r, f"{'figure-8' if figure8 else 'straight'}, no IMU, seed={seed}")


@pytest.mark.parametrize("seed", SEEDS)
def test_figure8_without_imu_asks_for_hold_when_it_loses_the_pose(ros, seed: int) -> None:
    r = _chain(ros, _script(figure8=True), seed, imu=False)
    assert (r["hold_calls"] > 0) == bool(r["err"].max() > EXCURSION_BAR_M)
