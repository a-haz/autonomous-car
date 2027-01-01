"""SimImuNode host contract tests, and the sim launch chain with its IMU, without ROS.

The rclpy stand-in in tests/conftest.py replaces ROS transport only. In the
chain tests a scripted command sequence goes to SimTwinNode. The messages it
publishes go unchanged to the real SimImuNode, SimGnssNode and LocNode, and
LocNode runs its own conversion, EkfLoc.step_sensors and HealthMonitor. DDS,
executors, timers and message serialization are not reached here.

Bounds, written before measuring:
- Adapter round trip, noise off: the yaw rate and acceleration that loc_node
  holds equal those of the twin step, compared with ==. The stamp is the twin's.
- Chain, noise seeds 0 to 2: the checks of test_sim_twin_node and
  test_sim_gnss_node, unchanged. Without a fault _check_no_fault (RMS 0.30 m
  after the first 3 s, maximum 1.0 m over the whole run, always healthy, no
  HOLD). With a 2 s dropout or a 2 s 5 m jump _check_fault (the same RMS and
  maximum, its settling windows and its health timing).
The same runs without an IMU are the strict xfails in test_sim_twin_node.py.

Added after measuring: the drive-off after LONG_WAIT_S = 120 s at standstill,
with the same bounds, a known failure kept as a strict xfail. At standstill
nothing observes the gyro bias, so the filter heading drifts by 0.01 rad/s.
Waits of 10, 30 and 60 s stayed within the bounds on every seed. After 120 s,
seeds 1 and 2 lose the pose and seed 0 does not, so one test covers all seeds.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from autocar_ctrl.bicycle import BicycleState, step, wrap
from autocar_loc.ekf import GYRO_BIAS_TRUE, SIGMA_ACCEL, SIGMA_GYRO
from autocar_loc.pose import COV_UNUSED
from autocar_vehicle_interface.sim_twin import SimTwin
from tests.conftest import ros  # noqa: F401
from test_sim_gnss_node import (DT, FAULT_S, GNSS_NODE, GNSS_TOPIC, HOLD_SERVICE, IMU_TOPIC, LOC_NODE, ORIGIN_PARAMS,
                                ROOT, SEEDS, T_FAULT, V_MPS, WHEEL_ODOM_TOPIC, _check_fault, _is_float)
from test_sim_twin_node import (_F64, _STR, _XYZ, COMMAND_TOPIC, TWIN_NODE, _check_no_fault, _command, _script,
                                _standstill_script, _Time, _typed)

IMU_NODE = ("autocar_vehicle_interface.sim_imu_node", "SimImuNode")
TRUTH_TOPIC = "/sim/imu_truth"
TRUTH_PARAMS = {"imu_truth_topic": TRUTH_TOPIC}
LONG_WAIT_S = 120.0
NOISE_OFF = {"sigma_gyro_radps": 0.0, "gyro_bias_radps": 0.0, "sigma_accel_mps2": 0.0}
_COV9 = (lambda v: len(v) == 9 and all(map(_is_float, v)), lambda: [0.0] * 9)
_Imu = _typed("Imu", {
    "header": _typed("Header", {"stamp": _Time, "frame_id": _STR}),
    "orientation": _typed("Quaternion", {**_XYZ, "w": (_is_float, 1.0)}),
    "orientation_covariance": _COV9,
    "angular_velocity": _typed("Vector3", _XYZ),
    "angular_velocity_covariance": _COV9,
    "linear_acceleration": _typed("Vector3", _XYZ),
    "linear_acceleration_covariance": _COV9,
})


def _truth(ros, t: float, yaw_rate: float = 0.1, accel: float = 0.5):
    return ros.Msg(header=ros.Msg(stamp=ros.stamp(t)), angular_velocity=ros.Msg(z=yaw_rate),
                   linear_acceleration=ros.Msg(x=accel))


def test_message_fields_are_valid_for_a_typed_imu(ros, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules["sensor_msgs.msg"], "Imu", _Imu, raising=False)
    twin = ros.make(*TWIN_NODE, start_v_mps=2.0, **TRUTH_PARAMS)
    imu = ros.make(*IMU_NODE)
    ros.deliver(twin, COMMAND_TOPIC, _command(ros, 0.2, 1.0))
    for t in (12.32, 12.34):
        ros.spin_once(twin, t)
        ros.deliver(imu, TRUTH_TOPIC, ros.last(twin, TRUTH_TOPIC))
    for msg, frame, var_gyro, var_accel in ((ros.last(twin, TRUTH_TOPIC), "base_link", 0.0, 0.0),
                                            (ros.last(imu, IMU_TOPIC), "imu_link", SIGMA_GYRO**2, SIGMA_ACCEL**2)):
        assert isinstance(msg, _Imu)
        assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (12, 340_000_000)
        assert msg.header.frame_id == frame
        # REP 145: -1 in the first element says there is no orientation estimate.
        assert list(msg.orientation_covariance) == [-1.0] + [0.0] * 8
        q, w, a = msg.orientation, msg.angular_velocity, msg.linear_acceleration
        assert (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 1.0)
        assert (w.x, w.y, a.y, a.z) == (0.0, 0.0, 0.0, 9.81)
        # The covariance is the white noise added. Axes that are not simulated are marked unused.
        gyro_cov = np.reshape(msg.angular_velocity_covariance, (3, 3))
        accel_cov = np.reshape(msg.linear_acceleration_covariance, (3, 3))
        assert np.array_equal(gyro_cov, np.diag([COV_UNUSED, COV_UNUSED, var_gyro]))
        assert np.array_equal(accel_cov, np.diag([var_accel, COV_UNUSED, COV_UNUSED]))


def test_twin_motion_round_trips_through_the_imu_node_and_loc_node(ros) -> None:
    twin, imu = ros.make(*TWIN_NODE, start_v_mps=3.0, **TRUTH_PARAMS), ros.make(*IMU_NODE, **NOISE_OFF)
    loc, ref = ros.make(*LOC_NODE), SimTwin(BicycleState(v=3.0))
    for k in range(400):
        ros.spin_once(twin, 1.0 + k * DT)
        ref.advance_to(round((1.0 + k * DT) * 1e9))
        ros.deliver(imu, TRUTH_TOPIC, ros.last(twin, TRUTH_TOPIC))
        msg = ros.last(imu, IMU_TOPIC)
        ros.deliver(loc, IMU_TOPIC, msg)
        assert (loc._gyro_z, loc._accel_x) == (ref.step_yaw_rate, ref.step_accel)
        assert msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec == ref.stamp_ns
        steer, accel = 0.7 * math.sin(0.05 * k), 3.0 * math.cos(0.03 * k)
        ros.deliver(twin, COMMAND_TOPIC, _command(ros, steer, accel))
        ref.set_command(steer, accel)
    assert len(imu.sent[IMU_TOPIC]) == 400


def test_producer_equals_the_imu_the_older_chain_tests_make_up(ros) -> None:
    """Same formula and same random stream as _chain in test_sim_twin_node, equal within 1e-9."""
    twin, imu = ros.make(*TWIN_NODE, **TRUTH_PARAMS), ros.make(*IMU_NODE, seed=2)
    rng = np.random.default_rng(1000 + 2)
    ref = prev = BicycleState()
    for k, (steer, accel) in enumerate(_script(figure8=True)):
        ros.spin_once(twin, k * DT)
        ros.deliver(imu, TRUTH_TOPIC, ros.last(twin, TRUTH_TOPIC))
        n, msg = rng.standard_normal(2), ros.last(imu, IMU_TOPIC)
        gyro = wrap(ref.yaw - prev.yaw) / DT + GYRO_BIAS_TRUE + SIGMA_GYRO * n[0]
        assert msg.angular_velocity.z == pytest.approx(gyro, abs=1e-9)
        assert msg.linear_acceleration.x == pytest.approx((ref.v - prev.v) / DT + SIGMA_ACCEL * n[1], abs=1e-9)
        ros.deliver(twin, COMMAND_TOPIC, _command(ros, steer, accel))
        prev, ref = ref, step(ref, steer, accel, DT)


def test_topics_and_parameters(ros) -> None:
    node = ros.make(*IMU_NODE)
    assert (list(node.subs), list(node.sent)) == ([TRUTH_TOPIC], [IMU_TOPIC])
    node = ros.make(*IMU_NODE, truth_topic="/other/truth", frame_id="imu_2", **NOISE_OFF)
    ros.deliver(node, "/other/truth", _truth(ros, 1.0))
    msg = ros.last(node, IMU_TOPIC)
    assert (msg.header.frame_id, msg.angular_velocity.z, msg.linear_acceleration.x) == ("imu_2", 0.1, 0.5)


def test_non_finite_truth_gives_no_sample(ros) -> None:
    node = ros.make(*IMU_NODE)
    ros.deliver(node, TRUTH_TOPIC, _truth(ros, 1.0, yaw_rate=float("nan")))
    ros.deliver(node, TRUTH_TOPIC, _truth(ros, 1.0, accel=float("inf")))
    assert node.sent[IMU_TOPIC] == []


def test_backward_clock_jump_replays_the_same_noise(ros) -> None:
    node = ros.make(*IMU_NODE, seed=5)
    for k in range(10):
        ros.spin_once(node, 1.0 + k * DT)
        ros.deliver(node, TRUTH_TOPIC, _truth(ros, 1.0 + k * DT))
    ros.rewind(node, 0.5)
    # Forward of the old stamps, so only the clock callback can have reset the producer.
    for k in range(10):
        ros.deliver(node, TRUTH_TOPIC, _truth(ros, 2.0 + k * DT))
    gyro = [m.angular_velocity.z for m in node.sent[IMU_TOPIC]]
    assert len(gyro) == 20 and gyro[:10] == gyro[10:] and len(set(gyro)) == 10


def test_vehicle_launch_does_not_start_the_simulated_imu() -> None:
    text = (ROOT / "deploy" / "autocar_bringup" / "launch" / "vehicle.launch.py").read_text(encoding="utf-8")
    assert "sim_imu" not in text and "imu_truth" not in text


def _chain(ros, script: list[tuple[float, float]], seed: int, **fault: float) -> dict:
    """The four nodes of sim.launch.py at 50 Hz. Same record as _chain in test_sim_twin_node."""
    twin, imu = ros.make(*TWIN_NODE, **TRUTH_PARAMS), ros.make(*IMU_NODE, seed=seed)
    gnss, loc = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, seed=seed, **fault), ros.make(*LOC_NODE, **ORIGIN_PARAMS)
    ref = BicycleState()
    rec: dict = {k: [] for k in ("t", "err", "healthy", "age", "acc", "rej", "hold")}
    for k, (steer, accel) in enumerate(script):
        t = k * DT
        ros.spin_once(twin, t)
        odom = ros.last(twin, WHEEL_ODOM_TOPIC)
        n_sent = len(gnss.sent[GNSS_TOPIC])
        ros.spin_once(gnss, t)
        ros.deliver(gnss, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(imu, TRUTH_TOPIC, ros.last(twin, TRUTH_TOPIC))
        ros.deliver(loc, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(loc, IMU_TOPIC, ros.last(imu, IMU_TOPIC))
        for msg in gnss.sent[GNSS_TOPIC][n_sent:]:
            ros.deliver(loc, GNSS_TOPIC, msg)
        ros.spin_once(loc, t)
        est = loc.last_estimate
        for key, value in (("t", t), ("err", math.hypot(est.x - ref.x, est.y - ref.y)), ("healthy", loc.healthy),
                           ("age", est.abs_age_s), ("acc", loc.ekf.n_fix_accepted), ("rej", loc.ekf.n_fix_rejected),
                           ("hold", loc.hold_required)):
            rec[key].append(value)
        ros.deliver(twin, COMMAND_TOPIC, _command(ros, steer, accel))
        ref = step(ref, steer, accel, DT)
    assert len(imu.sent[IMU_TOPIC]) == len(script)
    out = {k: np.array(v) for k, v in rec.items()}
    out["n_fixes"] = len(gnss.sent[GNSS_TOPIC])
    out["hold_calls"] = len(loc.clients[HOLD_SERVICE])
    out["end_v"] = ref.v
    return out


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("figure8", [False, True], ids=["straight", "figure8"])
def test_driving_with_the_simulated_imu_stays_near_ground_truth(ros, figure8: bool, seed: int) -> None:
    r = _chain(ros, _script(figure8), seed)
    assert r["end_v"] == pytest.approx(V_MPS)
    _check_no_fault(r, f"{'figure-8' if figure8 else 'straight'}, simulated IMU, seed={seed}")


@pytest.mark.parametrize("seed", SEEDS)
def test_standstill_with_the_simulated_imu_stays_near_ground_truth(ros, seed: int) -> None:
    r = _chain(ros, _standstill_script(), seed)
    _check_no_fault(r, f"standstill, simulated IMU, seed={seed}")


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fault", [
    {"dropout_start_s": T_FAULT, "dropout_duration_s": FAULT_S},
    {"jump_start_s": T_FAULT, "jump_duration_s": FAULT_S, "jump_x_m": 3.0, "jump_y_m": 4.0},
], ids=["dropout", "jump"])
def test_figure8_with_the_simulated_imu_survives_a_gnss_fault(ros, fault: dict, seed: int) -> None:
    r = _chain(ros, _script(figure8=True), seed, **fault)
    _check_fault(r, f"simulated IMU {next(iter(fault)).split('_')[0]} seed={seed}")


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="the gyro bias is not observed at standstill, so the heading is off after a long wait")
def test_driving_off_after_a_long_standstill_stays_near_ground_truth(ros) -> None:
    script = [(0.0, 0.0)] * round(LONG_WAIT_S / DT) + _script(figure8=True)
    runs = [_chain(ros, script, seed) for seed in SEEDS]
    for seed, r in zip(SEEDS, runs):
        _check_no_fault(r, f"figure-8 after {LONG_WAIT_S:.0f} s at standstill, simulated IMU, seed={seed}")
