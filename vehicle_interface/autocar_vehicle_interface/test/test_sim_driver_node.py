"""SimDriverNode host contract tests, and the full sim launch chain with the driver.

The rclpy stand-in in tests/conftest.py replaces ROS transport only. In the
chain tests SimDriverNode publishes VehicleCommand, those messages go to
SimTwinNode, and the twin's outputs go to SimImuNode, SimGnssNode and LocNode.
LocNode runs its own conversion, EkfLoc.step_sensors and HealthMonitor. DDS,
executors and message serialization are not reached here.

Bounds, written before measuring:
- Adapter: each published command equals the shared drive_profile sample, and
  the typed VehicleCommand fields accept the values (floats, uints, bool).
- Chain, noise seeds 0 to 2, straight and figure-8: the unchanged
  _check_no_fault of test_sim_twin_node (RMS 0.30 m after the first 3 s,
  maximum 1.0 m over the whole run, always healthy, no HOLD).
- First command arrives before FIRST_COMMAND_BAR_S = 1.0 s, well inside the
  60 s standstill window the sim launch docstring warns about.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from autocar_ctrl.bicycle import BicycleState, step
from autocar_vehicle_interface.drive_profile import FIGURE8, STANDSTILL, STRAIGHT, V_MPS, commands
from tests.conftest import ros  # noqa: F401
from test_sim_gnss_node import (DT, GNSS_NODE, GNSS_TOPIC, HOLD_SERVICE, IMU_TOPIC, LOC_NODE, ORIGIN_PARAMS, ROOT,
                                SEEDS, T_END, WHEEL_ODOM_TOPIC, _int)
from test_sim_imu_node import IMU_NODE, TRUTH_PARAMS
from test_sim_twin_node import (COMMAND_TOPIC, STATE_TOPIC, TWIN_NODE, _F64, _STR, _Time, _check_no_fault, _typed)

DRIVER_NODE = ("autocar_vehicle_interface.sim_driver_node", "SimDriverNode")
SOURCE = "sim_driver"
GEAR_DRIVE = 4
BLINKER_OFF = 0
FIRST_COMMAND_BAR_S = 1.0  # well inside the 60 s standstill window
_BOOL = (lambda v: type(v) is bool, False)
_VehicleCommand = _typed("VehicleCommand", {
    "header": _typed("Header", {"stamp": _Time, "frame_id": _STR}),
    "source": _STR,
    "steering_tire_angle_rad": _F64,
    "accel_mps2": _F64,
    "speed_ref_mps": _F64,
    "gear": (_int(0, 255), 0),
    "blinker": (_int(0, 255), 0),
    "hold": _BOOL,
    "seq": (_int(0, 2**32 - 1), 0),
})
_VehicleState = _typed("VehicleState", {
    "header": _typed("Header", {"stamp": _Time, "frame_id": _STR}),
    "v_mps": _F64,
    "yaw_rate_rps": _F64,
    "steering_tire_angle_rad": _F64,
    "accel_mps2": _F64,
    "gear": (_int(0, 255), 0),
    "estop_latched": _BOOL,
    "rc_override": _BOOL,
    "mcu_ok": _BOOL,
    "collision": _BOOL,
})


def test_message_fields_are_valid_for_a_typed_command(ros, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules["autocar_msgs.msg"], "VehicleCommand", _VehicleCommand, raising=False)
    node = ros.make(*DRIVER_NODE, profile=STRAIGHT)
    ros.spin_once(node, 0.0)
    msg = ros.last(node, COMMAND_TOPIC)
    assert isinstance(msg, _VehicleCommand)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (0, 0)
    assert msg.source == SOURCE
    assert (msg.gear, msg.blinker, msg.hold, msg.seq) == (GEAR_DRIVE, BLINKER_OFF, False, 0)
    assert msg.speed_ref_mps == V_MPS
    assert (msg.steering_tire_angle_rad, msg.accel_mps2) == commands(STRAIGHT)[0]


def test_driver_round_trips_the_shared_profile(ros) -> None:
    for profile in (STANDSTILL, STRAIGHT, FIGURE8):
        want = commands(profile)
        node = ros.make(*DRIVER_NODE, profile=profile)
        assert list(node.sent) == [COMMAND_TOPIC]
        for k, (steer, accel) in enumerate(want):
            ros.spin_once(node, k * DT)
            msg = ros.last(node, COMMAND_TOPIC)
            assert (msg.steering_tire_angle_rad, msg.accel_mps2, msg.seq) == (steer, accel, k)
            assert msg.source == SOURCE and msg.hold is False
        # After the finite profile the last sample is held.
        ros.spin_once(node, len(want) * DT)
        last = ros.last(node, COMMAND_TOPIC)
        assert (last.steering_tire_angle_rad, last.accel_mps2) == want[-1]
        assert last.seq == len(want)


def test_twin_state_fields_are_valid_for_a_typed_vehicle_state(ros, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules["autocar_msgs.msg"], "VehicleState", _VehicleState, raising=False)
    twin = ros.make(*TWIN_NODE, start_v_mps=2.0)
    ros.deliver(twin, COMMAND_TOPIC, ros.Msg(steering_tire_angle_rad=0.2, accel_mps2=1.0))
    ros.spin_once(twin, 0.0)  # first tick only fixes the clock grid
    ros.spin_once(twin, DT)  # one plant step
    msg = ros.last(twin, STATE_TOPIC)
    assert isinstance(msg, _VehicleState)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (0, 20_000_000)
    assert msg.header.frame_id == "base_link"
    assert msg.v_mps == pytest.approx(2.0 + 1.0 * DT)
    assert msg.steering_tire_angle_rad == 0.2
    assert msg.accel_mps2 == pytest.approx(1.0)
    assert msg.mcu_ok is True
    assert (msg.estop_latched, msg.rc_override, msg.collision) == (False, False, False)


def test_backward_clock_jump_replays_the_profile(ros) -> None:
    node = ros.make(*DRIVER_NODE, profile=FIGURE8)
    for k in range(10):
        ros.spin_once(node, 1.0 + k * DT)
    first = [(m.steering_tire_angle_rad, m.accel_mps2) for m in node.sent[COMMAND_TOPIC]]
    ros.rewind(node, 0.5)
    for k in range(10):
        ros.spin_once(node, 0.5 + k * DT)
    second = [(m.steering_tire_angle_rad, m.accel_mps2) for m in node.sent[COMMAND_TOPIC][10:]]
    assert first == second


def test_vehicle_launch_does_not_start_the_driver() -> None:
    text = (ROOT / "deploy" / "autocar_bringup" / "launch" / "vehicle.launch.py").read_text(encoding="utf-8")
    assert "sim_driver" not in text and "drive_profile" not in text


def _chain(ros, profile: str, seed: int) -> dict:
    """The five nodes of sim.launch.py at 50 Hz, with the driver feeding the twin.

    Order matches test_sim_imu_node._chain: twin pose first, then sensors and loc,
    then the command for the next step. The driver publishes that command.
    """
    twin = ros.make(*TWIN_NODE, **TRUTH_PARAMS)
    driver = ros.make(*DRIVER_NODE, profile=profile)
    imu = ros.make(*IMU_NODE, seed=seed)
    gnss = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, seed=seed)
    loc = ros.make(*LOC_NODE, **ORIGIN_PARAMS)
    ref = BicycleState()
    rec: dict = {k: [] for k in ("t", "err", "healthy", "age", "acc", "rej", "hold")}
    first_cmd_t = None
    script = commands(profile)
    for k, (steer, accel) in enumerate(script):
        t = k * DT
        ros.spin_once(twin, t)
        odom = ros.last(twin, WHEEL_ODOM_TOPIC)
        n_sent = len(gnss.sent[GNSS_TOPIC])
        ros.spin_once(gnss, t)
        ros.deliver(gnss, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(imu, "/sim/imu_truth", ros.last(twin, "/sim/imu_truth"))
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
        ros.spin_once(driver, t)
        cmd = ros.last(driver, COMMAND_TOPIC)
        if first_cmd_t is None:
            first_cmd_t = t
        assert (cmd.steering_tire_angle_rad, cmd.accel_mps2) == (steer, accel)
        ros.deliver(twin, COMMAND_TOPIC, cmd)
        ref = step(ref, steer, accel, DT)
    assert len(imu.sent[IMU_TOPIC]) == len(script)
    out = {k: np.array(v) for k, v in rec.items()}
    out["n_fixes"] = len(gnss.sent[GNSS_TOPIC])
    out["hold_calls"] = len(loc.clients[HOLD_SERVICE])
    out["end_v"] = ref.v
    out["first_cmd_t"] = first_cmd_t
    out["state_count"] = len(twin.sent[STATE_TOPIC])
    return out


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("profile", [STRAIGHT, FIGURE8], ids=["straight", "figure8"])
def test_driver_chain_stays_near_ground_truth(ros, profile: str, seed: int) -> None:
    r = _chain(ros, profile, seed)
    assert r["end_v"] == pytest.approx(V_MPS)
    assert r["first_cmd_t"] is not None and r["first_cmd_t"] < FIRST_COMMAND_BAR_S
    assert r["state_count"] == round(T_END / DT)
    _check_no_fault(r, f"driver {profile}, simulated IMU, seed={seed}")
