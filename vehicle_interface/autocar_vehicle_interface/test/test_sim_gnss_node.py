"""SimGnssNode host contract tests, and the live GNSS chain on the bicycle twin.

The rclpy stand-in in tests/conftest.py replaces ROS transport only. In the
chain tests the twin drives an open-loop figure-8, SimGnssNode turns its true
pose into NavSatFix messages, those exact messages go to the real LocNode, and
LocNode runs its own conversion, EkfLoc.step_sensors and HealthMonitor. IMU and
wheel odometry carry the noise documented in autocar_loc.ekf.

Bounds, written before measuring, for noise seeds 0, 1 and 2:
- Outside the fault and after SETTLE_S = 3.0 s (from the start, and again from
  the end of the fault; test_ekf uses the same recovery time), the RMS position
  error is below one single-axis fix sigma, 0.30 m. A raw fix has 0.42 m RMS.
- The error never exceeds EXCURSION_BAR_M = 1.0 m, the design loc_drop bar.
- The last good fix is 0.1 s before the fault. Its age passes T_ABS_STALE_S at
  0.42 s, and loc turns unhealthy once that lasted over UNHEALTHY_HOLD_S, at
  1.44 s. This is the arithmetic test_g2_gnss_jump already uses.
- loc is healthy again on the first fix after the fault, and a 2 s fault never
  asks for a supervisor HOLD.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from autocar_bringup.launch_contract import DEFAULT_MAP, load_map_origin
from autocar_ctrl.bicycle import L_TWIN, BicycleState, wrap
from autocar_loc.ekf import GYRO_BIAS_TRUE, SIGMA_ACCEL, SIGMA_GNSS_M, SIGMA_GYRO, SIGMA_ODOM_V
from autocar_vehicle_interface.bicycle import BicycleBackend
from tests.conftest import ros  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
CENTERLINE = ROOT / "maps" / "figure8_v0" / "centerline.csv"
ORIGIN = load_map_origin(DEFAULT_MAP)
GNSS_NODE = ("autocar_vehicle_interface.sim_gnss_node", "SimGnssNode")
LOC_NODE = ("autocar_loc.loc_node", "LocNode")
GNSS_TOPIC = "/sensors/gnss"
IMU_TOPIC = "/sensors/imu"
WHEEL_ODOM_TOPIC = "/vehicle/wheel_odom"
HOLD_SERVICE = "/supervisor/hold"
ORIGIN_PARAMS = {"origin_lat_deg": ORIGIN.lat_deg, "origin_lon_deg": ORIGIN.lon_deg}

DT = 0.02
V_MPS = 5.0
T_FAULT = 15.0
FAULT_S = 2.0
T_END = 30.0
SETTLE_S = 3.0
RMS_BAR_M = SIGMA_GNSS_M
EXCURSION_BAR_M = 1.0
UNHEALTHY_AT_S = 1.44
SEEDS = (0, 1, 2)


def _odom(ros, x: float, y: float, yaw: float = 0.0, v: float = 0.0):
    return ros.Msg(
        pose=ros.Msg(pose=ros.Msg(
            position=ros.Msg(x=x, y=y, z=0.0),
            orientation=ros.Msg(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw)),
        )),
        twist=ros.Msg(twist=ros.Msg(linear=ros.Msg(x=v, y=0.0, z=0.0))),
    )


def _pose_at(ros, node, t: float, x: float = 1.0, y: float = 2.0) -> None:
    ros.spin_once(node, t)
    ros.deliver(node, WHEEL_ODOM_TOPIC, _odom(ros, x, y))


class _Typed:
    """Field checks a generated Python message makes: known name, exact type, range."""

    FIELDS: dict = {}

    def __init__(self) -> None:
        for name, (_, default) in self.FIELDS.items():
            object.__setattr__(self, name, default() if callable(default) else default)

    def __setattr__(self, name: str, value: object) -> None:
        assert name in self.FIELDS, name
        check, _ = self.FIELDS[name]
        assert check(value), (name, value)
        object.__setattr__(self, name, value)


def _int(lo: int, hi: int):
    return lambda v: type(v) is int and lo <= v <= hi


def _is_float(v: object) -> bool:
    return isinstance(v, float)


class _Header(_Typed):
    FIELDS = {
        "stamp": (lambda v: _int(-(2**31), 2**31 - 1)(v.sec) and _int(0, 2**32 - 1)(v.nanosec), None),
        "frame_id": (lambda v: isinstance(v, str), ""),
    }


class _NavSatStatus(_Typed):
    # Jazzy defaults to STATUS_UNKNOWN = -2, which loc_node rejects.
    FIELDS = {"status": (_int(-128, 127), -2), "service": (_int(0, 65535), 0)}


class _NavSatFix(_Typed):
    FIELDS = {
        "header": (lambda v: isinstance(v, _Header), _Header),
        "status": (lambda v: isinstance(v, _NavSatStatus), _NavSatStatus),
        "latitude": (_is_float, 0.0),
        "longitude": (_is_float, 0.0),
        "altitude": (_is_float, 0.0),
        "position_covariance": (lambda v: len(v) == 9 and all(map(_is_float, v)), lambda: [0.0] * 9),
        "position_covariance_type": (_int(0, 255), 0),
    }


def test_message_fields_are_valid_for_a_typed_navsatfix(ros, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules["sensor_msgs.msg"], "NavSatFix", _NavSatFix, raising=False)
    node = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, origin_alt_m=7.0, sigma_v_m=0.0)
    _pose_at(ros, node, 12.34)
    msg = ros.last(node, GNSS_TOPIC)
    assert isinstance(msg, _NavSatFix)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (12, 340_000_000)
    assert msg.header.frame_id == "gnss_link"
    assert (msg.status.status, msg.status.service) == (0, 1)  # STATUS_FIX, SERVICE_GPS
    assert msg.altitude == 7.0
    assert msg.position_covariance == pytest.approx([SIGMA_GNSS_M**2, 0, 0, 0, SIGMA_GNSS_M**2, 0, 0, 0, 0.0])
    assert msg.position_covariance_type == 2  # COVARIANCE_TYPE_DIAGONAL_KNOWN


def test_unset_origin_is_refused(ros) -> None:
    with pytest.raises(ValueError, match="origin"):
        ros.make(*GNSS_NODE)


def test_rate_windows_and_truth_topic_parameters(ros) -> None:
    node = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, truth_topic="/sim/truth", rate_hz=5.0, dropout_start_s=2.0,
                    dropout_duration_s=1.0)
    assert list(node.subs) == ["/sim/truth"]
    for k in range(200):
        ros.spin_once(node, k * DT)
        ros.deliver(node, "/sim/truth", _odom(ros, 1.0, 2.0))
    stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in node.sent[GNSS_TOPIC]]
    assert stamps == pytest.approx([k * 0.2 for k in range(20) if not 10 <= k < 15])


def test_no_fix_without_a_finite_pose(ros) -> None:
    node = ros.make(*GNSS_NODE, **ORIGIN_PARAMS)
    ros.spin_once(node, 1.0)
    _pose_at(ros, node, 1.1, x=float("nan"))
    assert node.sent[GNSS_TOPIC] == []
    _pose_at(ros, node, 1.2)
    assert len(node.sent[GNSS_TOPIC]) == 1


def test_backward_clock_jump_replays_the_same_fixes(ros) -> None:
    node = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, seed=5)
    for k in range(10):
        _pose_at(ros, node, 1.0 + 0.1 * k)
    ros.rewind(node, 0.5)
    # Forward of the old stamps, so only the clock callback can have reset the producer.
    for k in range(10):
        _pose_at(ros, node, 2.0 + 0.1 * k)
    lat = [m.latitude for m in node.sent[GNSS_TOPIC]]
    assert len(lat) == 20 and lat[:10] == lat[10:]


def test_noise_off_round_trip_through_loc_node(ros) -> None:
    gnss = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, sigma_h_m=0.0, sigma_v_m=0.0)
    loc = ros.make(*LOC_NODE, **ORIGIN_PARAMS)
    with CENTERLINE.open(encoding="utf-8") as f:
        pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
    worst = 0.0
    for i, (x, y) in enumerate(pts):
        _pose_at(ros, gnss, 0.1 * i, x, y)
        assert len(gnss.sent[GNSS_TOPIC]) == i + 1
        ros.deliver(loc, GNSS_TOPIC, ros.last(gnss, GNSS_TOPIC))
        xr, yr = loc._pending_gnss_xy
        worst = max(worst, math.hypot(xr - x, yr - y))
    print(f"GNSS node to loc_node round trip points={len(pts)} max_err={worst:.3e} m")
    assert worst < 0.01


def test_vehicle_launch_does_not_start_the_simulated_receiver() -> None:
    text = (ROOT / "deploy" / "autocar_bringup" / "launch" / "vehicle.launch.py").read_text(encoding="utf-8")
    assert "sim_gnss" not in text


def _drive(ros, seed: int, **fault: float) -> dict:
    """T_END seconds of the twin through SimGnssNode and LocNode at 50 Hz."""
    gnss = ros.make(*GNSS_NODE, **ORIGIN_PARAMS, seed=seed, **fault)
    loc = ros.make(*LOC_NODE, **ORIGIN_PARAMS)
    with CENTERLINE.open(encoding="utf-8") as f:
        cl = np.array([[float(r[k]) for k in ("x", "y", "yaw", "curvature")] for r in csv.DictReader(f)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cl[:, 0]), np.diff(cl[:, 1])))])
    twin = BicycleBackend(BicycleState(cl[0, 0], cl[0, 1], cl[0, 2], V_MPS))
    rng = np.random.default_rng(1000 + seed)  # IMU and odometry, separate from the GNSS stream
    prev = twin.state
    rec: dict = {k: [] for k in ("t", "err", "healthy", "age", "acc", "rej", "hold")}
    for k in range(round(T_END / DT)):
        t = k * DT
        st = twin.state
        n = rng.standard_normal(3)
        gyro = wrap(st.yaw - prev.yaw) / DT + GYRO_BIAS_TRUE + SIGMA_GYRO * n[0]
        accel = (st.v - prev.v) / DT + SIGMA_ACCEL * n[1]
        odom = _odom(ros, st.x, st.y, st.yaw, st.v + SIGMA_ODOM_V * n[2])
        n_sent = len(gnss.sent[GNSS_TOPIC])
        ros.spin_once(gnss, t)
        ros.deliver(gnss, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(loc, WHEEL_ODOM_TOPIC, odom)
        ros.deliver(loc, IMU_TOPIC, ros.Msg(angular_velocity=ros.Msg(x=0.0, y=0.0, z=gyro),
                                            linear_acceleration=ros.Msg(x=accel, y=0.0, z=9.81)))
        for msg in gnss.sent[GNSS_TOPIC][n_sent:]:
            ros.deliver(loc, GNSS_TOPIC, msg)
        ros.spin_once(loc, t)
        est = loc.last_estimate
        rec["t"].append(t)
        rec["err"].append(math.hypot(est.x - st.x, est.y - st.y))
        rec["healthy"].append(loc.healthy)
        rec["age"].append(est.abs_age_s)
        rec["acc"].append(loc.ekf.n_fix_accepted)
        rec["rej"].append(loc.ekf.n_fix_rejected)
        rec["hold"].append(loc.hold_required)
        prev = st
        twin.set_command(math.atan(L_TWIN * float(np.interp(V_MPS * t, s, cl[:, 3]))), 0.0)
        twin.step(DT)
    out = {k: np.array(v) for k, v in rec.items()}
    out["n_fixes"] = len(gnss.sent[GNSS_TOPIC])
    out["hold_calls"] = len(loc.clients[HOLD_SERVICE])
    return out


def _check_fault(r: dict, label: str) -> None:
    t, err, healthy = r["t"], r["err"], r["healthy"]
    t_clear = T_FAULT + FAULT_S
    settled = ((t >= SETTLE_S) & (t < T_FAULT)) | (t >= t_clear + SETTLE_S)
    rms = float(np.sqrt(np.mean(err[settled] ** 2)))
    bad = t[~healthy]
    print(f"GNSS chain {label} fixes={r['n_fixes']} accepted={r['acc'][-1]} rejected={r['rej'][-1]}  "
          f"rms={rms:.4f} m max_settled={err[settled].max():.4f} m max_all={err.max():.4f} m "
          f"max_age={r['age'].max():.2f} s  "
          f"unhealthy_at={bad[0] - T_FAULT if bad.size else math.nan:.2f} s "
          f"healthy_at={bad[-1] + DT - T_FAULT if bad.size else math.nan:.2f} s after fault start")
    assert rms < RMS_BAR_M
    assert err.max() < EXCURSION_BAR_M
    # One unhealthy stretch: from the stale limit plus the hold to the first fix after the fault.
    assert np.array_equal(~healthy, (t > T_FAULT + UNHEALTHY_AT_S - DT / 2) & (t < t_clear - DT / 2))
    assert not r["hold"].any() and r["hold_calls"] == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_twin_dropout_is_stale_then_recovers(ros, seed: int) -> None:
    r = _drive(ros, seed, dropout_start_s=T_FAULT, dropout_duration_s=FAULT_S)
    _check_fault(r, f"dropout seed={seed}")
    assert r["n_fixes"] == round((T_END - FAULT_S) * 10.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_twin_jump_is_gated_out_then_recovers(ros, seed: int) -> None:
    r = _drive(ros, seed, jump_start_s=T_FAULT, jump_duration_s=FAULT_S, jump_x_m=3.0, jump_y_m=4.0)
    _check_fault(r, f"jump seed={seed}")
    before, last = np.searchsorted(r["t"], [T_FAULT - DT / 2, T_FAULT + FAULT_S - DT / 2]) - 1
    assert r["acc"][last] == r["acc"][before]
    assert r["rej"][last] - r["rej"][before] == round(FAULT_S * 10.0)
