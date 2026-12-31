"""Simulated IMU core (imu_sim.SimImu) on the bicycle twin. No ROS.

Bounds, written before measuring:
- Noise off, every sample equals the motion of a plain loop over
  autocar_ctrl.bicycle.step (yaw difference and speed difference over the step)
  within EXACT_TOL = 1e-9 rad/s and m/s^2.
- Noise on, over N_SAMPLES = 20000 steps the error against that true motion has
  a sample sigma within SIGMA_TOL = 3 % of the configured one (6 standard
  errors, as in test_gnss_sim) and a mean within 5 standard errors,
  5 sigma / sqrt(N), of the configured bias (gyro) or of zero (accelerometer).
- The error is white and the axes are independent: the lag-1 autocorrelations
  and the correlation between the axes are within 5 / sqrt(N) of zero.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from autocar_ctrl.bicycle import V_MAX, BicycleState, step, wrap
from autocar_loc.ekf import GYRO_BIAS_TRUE, SIGMA_ACCEL, SIGMA_GYRO
from autocar_vehicle_interface.imu_sim import SimImu
from autocar_vehicle_interface.sim_twin import MAX_GAP_S, SimTwin

DT_NS = 20_000_000
DT = 0.02
N_SAMPLES = 20_000
EXACT_TOL = 1e-9
SIGMA_TOL = 0.03
START = BicycleState(1.0, -2.0, 0.3, 2.0)


def _run(imu: SimImu, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Samples and true motion, one row of (yaw rate, accel) per step. The script also hits every limit."""
    twin, ref = SimTwin(START), START
    twin.advance_to(0)
    got, true = [], []
    for k in range(1, n + 1):
        steer, accel = 0.8 * math.sin(0.02 * k), 4.0 * math.cos(0.011 * k)
        twin.set_command(steer, accel)
        assert twin.advance_to(k * DT_NS)
        s = imu.step(twin.stamp_ns, twin.step_yaw_rate, twin.step_accel)
        assert s.stamp_ns == k * DT_NS
        prev, ref = ref, step(ref, steer, accel, DT)
        got.append((s.gyro_z, s.accel_x))
        true.append((wrap(ref.yaw - prev.yaw) / DT, (ref.v - prev.v) / DT))
    return np.array(got), np.array(true)


def test_defaults_match_the_ekf_noise_model() -> None:
    imu = SimImu()
    assert (imu.sigma_gyro, imu.gyro_bias, imu.sigma_accel) == (SIGMA_GYRO, GYRO_BIAS_TRUE, SIGMA_ACCEL)
    assert (SIGMA_GYRO, GYRO_BIAS_TRUE, SIGMA_ACCEL) == (0.005, 0.01, 0.05)


def test_noise_off_samples_are_the_true_motion() -> None:
    got, true = _run(SimImu(sigma_gyro=0.0, gyro_bias=0.0, sigma_accel=0.0), 2000)
    worst = np.abs(got - true).max(axis=0)
    print(f"IMU noise off steps=2000 max_err gyro={worst[0]:.2e} rad/s accel={worst[1]:.2e} m/s^2")
    assert np.all(worst < EXACT_TOL)
    assert np.abs(true[:, 0]).max() > 1.0 and np.ptp(true[:, 1]) > 5.0  # the script does move the car


def test_noise_matches_the_model_over_many_samples() -> None:
    got, true = _run(SimImu(seed=0), N_SAMPLES)
    e = got - true
    mean, sigma = e.mean(axis=0), e.std(axis=0, ddof=1)
    z = (e - mean) / sigma
    lag1, cross = np.mean(z[1:] * z[:-1], axis=0), float(np.mean(z[:, 0] * z[:, 1]))
    print(f"IMU noise n={N_SAMPLES} gyro mean={mean[0]:.6f} sigma={sigma[0]:.6f} rad/s  accel mean={mean[1]:+.6f} "
          f"sigma={sigma[1]:.6f} m/s^2  lag1={lag1[0]:+.4f}, {lag1[1]:+.4f} cross={cross:+.4f}")
    want = np.array([SIGMA_GYRO, SIGMA_ACCEL])
    assert sigma == pytest.approx(want, rel=SIGMA_TOL)
    assert np.all(np.abs(mean - (GYRO_BIAS_TRUE, 0.0)) < 5.0 * want / math.sqrt(N_SAMPLES))
    assert max(*np.abs(lag1), abs(cross)) < 5.0 / math.sqrt(N_SAMPLES)


def test_same_seed_same_output_and_reset_replays_it() -> None:
    a = SimImu(seed=3)
    first = _run(a, 200)[0]
    assert np.array_equal(first, _run(SimImu(seed=3), 200)[0])
    assert not np.array_equal(first, _run(SimImu(seed=4), 200)[0])
    a.reset()
    assert np.array_equal(first, _run(a, 200)[0])
    # Stamps going back to the start are a sim restart, no explicit reset needed.
    assert np.array_equal(first, _run(a, 200)[0])


def test_twin_motion_is_the_mean_over_the_steps_of_one_call() -> None:
    twin, ref = SimTwin(START), [START]
    for _ in range(3):
        ref.append(step(ref[-1], 0.4, 1.5, DT))
    twin.advance_to(0)
    twin.set_command(0.4, 1.5)
    assert twin.advance_to(3 * DT_NS)
    assert twin.step_yaw_rate == pytest.approx(wrap(ref[3].yaw - ref[0].yaw) / (3 * DT), abs=EXACT_TOL)
    assert twin.step_accel == pytest.approx(1.5, abs=EXACT_TOL)
    assert not twin.advance_to(3 * DT_NS + 1)  # nothing due, the last motion stays
    assert twin.step_accel == pytest.approx(1.5, abs=EXACT_TOL)


def test_twin_motion_is_zero_when_no_step_ran_or_a_limit_holds_the_speed() -> None:
    twin = SimTwin(BicycleState(v=V_MAX))
    twin.advance_to(0)
    twin.set_command(0.2, 2.0)
    twin.advance_to(DT_NS)
    assert twin.step_accel == 0.0 and twin.step_yaw_rate > 0.0
    twin.advance_to(DT_NS + round(2.0 * MAX_GAP_S * 1e9))  # a pause does not move the car
    assert (twin.step_accel, twin.step_yaw_rate) == (0.0, 0.0)
    twin.advance_to(twin.stamp_ns + DT_NS)
    assert twin.step_yaw_rate > 0.0
    twin.reset()
    assert (twin.step_accel, twin.step_yaw_rate) == (0.0, 0.0)


@pytest.mark.parametrize("kwargs", [
    {"sigma_gyro": -0.1}, {"sigma_accel": float("nan")}, {"gyro_bias": float("inf")}, {"seed": -1},
])
def test_bad_configuration_is_refused(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SimImu(**kwargs)


def test_non_finite_motion_is_refused() -> None:
    for motion in ((float("nan"), 0.0), (0.0, float("inf"))):
        with pytest.raises(ValueError, match="motion"):
            SimImu().step(0, *motion)
