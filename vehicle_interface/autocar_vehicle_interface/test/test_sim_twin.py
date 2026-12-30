"""SimTwin stepping logic (sim_twin.py). No ROS.

Rule, written before running: the twin state equals a plain loop over
autocar_ctrl.bicycle.step with the same commands, compared with ==, no tolerance.
"""
from __future__ import annotations

import math

import pytest
from autocar_ctrl.bicycle import A_MAX, A_MIN, DELTA_MAX, L_TWIN, BicycleParams, BicycleState, step
from autocar_vehicle_interface.sim_twin import MAX_GAP_S, SimTwin

DT_NS = 20_000_000
DT = 0.02
START = BicycleState(1.0, -2.0, 0.3, 2.0)


def _script(n: int) -> list[tuple[float, float]]:
    """Steer and accel that also run into the steer, accel and speed limits."""
    return [(0.8 * math.sin(0.02 * k), 4.0 * math.cos(0.011 * k)) for k in range(n)]


def _reference(script: list[tuple[float, float]], params: BicycleParams = BicycleParams()) -> list[BicycleState]:
    states = [START]
    for steer, accel in script:
        states.append(step(states[-1], steer, accel, DT, params))
    return states


@pytest.mark.parametrize("params", [None, BicycleParams(a_min=-6.0)])
def test_scripted_commands_follow_the_bicycle_model_exactly(params: BicycleParams | None) -> None:
    script = _script(1500)
    ref = _reference(script, params or BicycleParams())
    assert any(abs(s) > DELTA_MAX for s, _ in script)
    assert any(a > A_MAX for _, a in script) and any(a < A_MIN for _, a in script)
    assert min(s.v for s in ref) == 0.0 and max(s.v for s in ref) == BicycleParams().v_max
    twin = SimTwin(START, params)
    assert twin.advance_to(0) and twin.state == START
    for k, cmd in enumerate(script):
        assert twin.set_command(*cmd)
        assert twin.advance_to((k + 1) * DT_NS)
        assert twin.state == ref[k + 1]
        assert twin.stamp_ns == (k + 1) * DT_NS


def test_timer_jitter_does_not_change_the_motion() -> None:
    script = _script(500)
    ref = _reference(script)
    twin = SimTwin(START)
    twin.advance_to(0)
    for k, cmd in enumerate(script):
        twin.set_command(*cmd)
        assert twin.advance_to((k + 1) * DT_NS + round(9e6 * math.sin(k)))  # up to 9 ms early or late
        assert (twin.stamp_ns, twin.state) == ((k + 1) * DT_NS, ref[k + 1])


def test_slow_clock_runs_every_step_and_a_fast_one_waits() -> None:
    ref = _reference([(0.2, 1.0)] * 90)
    twin = SimTwin(START)
    twin.advance_to(0)
    twin.set_command(0.2, 1.0)
    for i in range(1, 31):  # 60 ms between calls, three steps each
        assert twin.advance_to(3 * i * DT_NS)
        assert twin.state == ref[3 * i]
    assert not twin.advance_to(90 * DT_NS + 5_000_000)
    assert twin.state == ref[90]


def test_clock_gaps_do_not_move_the_car() -> None:
    twin = SimTwin(START)
    twin.advance_to(0)
    twin.advance_to(round(MAX_GAP_S * 1e9))  # the longest gap that still counts as driving
    assert twin.state.x > START.x
    for now_ns in (10_000_000_000, 5_000_000_000):  # a pause, then a wall clock set back
        before = twin.state
        assert twin.advance_to(now_ns)
        assert (twin.stamp_ns, twin.state) == (now_ns, before)
    twin.advance_to(5_000_000_000 + DT_NS)
    assert twin.state == step(before, 0.0, 0.0, DT)


def test_reset_goes_back_to_the_start_without_a_command() -> None:
    twin = SimTwin(START)
    twin.advance_to(0)
    twin.set_command(0.3, 2.0)
    twin.advance_to(DT_NS)
    twin.reset()
    assert twin.stamp_ns is None and twin.state == START
    twin.advance_to(0)
    twin.advance_to(DT_NS)
    assert twin.state == step(START, 0.0, 0.0, DT)


def test_non_finite_command_is_refused_and_the_old_one_stays() -> None:
    twin = SimTwin(START)
    twin.advance_to(0)
    assert twin.set_command(0.1, 1.0)
    for bad in ((float("nan"), 0.0), (0.0, float("nan")), (float("inf"), 0.0), (0.0, float("-inf"))):
        assert not twin.set_command(*bad)
    twin.advance_to(DT_NS)
    assert twin.state == step(START, 0.1, 1.0, DT)
    assert twin.yaw_rate == twin.state.v * math.tan(0.1) / L_TWIN


def test_bad_configuration_is_refused() -> None:
    for rate_hz in (0.0, -50.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="rate_hz"):
            SimTwin(rate_hz=rate_hz)
    with pytest.raises(ValueError, match="start state"):
        SimTwin(BicycleState(x=float("nan")))
