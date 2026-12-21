"""Host contract tests for ScenarioInjectNode using the rclpy stand-in in tests/conftest.py."""
from __future__ import annotations

import math
from pathlib import Path

from autocar_scenario_runner import cut_in, lost_loc, red_light
from autocar_scenario_runner.score import load_catalog
from tests.conftest import ros  # noqa: F401

CATALOG = Path(__file__).resolve().parents[3] / "scenarios" / "catalog.yaml"
MOD = ("autocar_scenario_runner.inject_node", "ScenarioInjectNode")


def _call(ros, node, service: str, t: float):
    node.now_ns = round(t * 1e9)
    return node.services[service](ros.Msg(), ros.Msg())


def test_service_names_match_catalog_verbatim(ros) -> None:
    cat = load_catalog(CATALOG)
    node = ros.make(*MOD)
    expected = {cat.inject[sid] for sid in cat.scenario_ids}
    assert expected == {
        "/scenario/inject/cut_in",
        "/scenario/inject/red_light",
        "/scenario/inject/loc_drop",
    }
    assert set(node.services.keys()) == expected


def test_cut_in_service_arms_actor_and_rejects_duplicate(ros) -> None:
    sp = cut_in.spec_from_catalog(CATALOG)
    node = ros.make(*MOD)
    assert node.cut_in_actor(ego_s=20.0, ego_v=5.0, now=9.0) is None

    resp = _call(ros, node, "/scenario/inject/cut_in", t=10.0)
    assert resp.success is True
    assert "10.00" in resp.message

    # At spawn: lead_dx ahead, full lane_offset left, v = ego_v + v_rel.
    a0 = node.cut_in_actor(ego_s=20.0, ego_v=5.0, now=10.0)
    assert a0 is not None
    assert math.isclose(a0["s"], 20.0 + sp.lead_dx)
    assert math.isclose(a0["d"], sp.lane_offset)
    assert math.isclose(a0["v"], 5.0 + sp.v_rel)
    assert a0["classification"] == cut_in.CLASS_CAR

    # Duplicate trigger returns success=False without corrupting spawn state.
    dup = _call(ros, node, "/scenario/inject/cut_in", t=11.0)
    assert dup.success is False
    assert "already active" in dup.message

    # Mid-merge (1.0 s hold + 1.5 s into 3.0 s half-cosine -> half lane_offset).
    a_mid = node.cut_in_actor(ego_s=32.5, ego_v=5.0, now=12.5)
    assert a_mid is not None
    assert math.isclose(a_mid["d"], 0.5 * sp.lane_offset, abs_tol=1e-6)
    assert math.isclose(a_mid["s"], 20.0 + sp.lead_dx + (5.0 + sp.v_rel) * 2.5)

    # Post-merge (t >= 10 + 1.0 + 3.0 = 14.0 s -> d == 0.0).
    a_end = node.cut_in_actor(ego_s=40.0, ego_v=5.0, now=14.5)
    assert a_end is not None and math.isclose(a_end["d"], 0.0)


def test_red_light_service_arms_injector_and_rejects_duplicate(ros) -> None:
    sp = red_light.spec_from_catalog(CATALOG)
    node = ros.make(*MOD)
    assert not node.light_table.is_red(1)

    resp = _call(ros, node, "/scenario/inject/red_light", t=5.0)
    assert resp.success is True
    assert "5.00" in resp.message

    # Duplicate trigger rejected cleanly.
    dup = _call(ros, node, "/scenario/inject/red_light", t=5.5)
    assert dup.success is False
    assert "already active" in dup.message

    # Far from stop line (line_d = -20 m > v * t_to_line_s = 10 m): stays GREEN.
    node.step_red_light(line_d=-20.0, v=5.0, dt=0.02, now=6.0)
    assert not node.light_table.is_red(1)

    # Inside t_to_line_s window (line_d = -9.5 m <= 5.0 * 2.0): flips RED.
    msg = node.step_red_light(line_d=-9.5, v=5.0, dt=0.02, now=8.0)
    assert node.light_table.is_red(1)
    assert msg == {"lights": [{"lanelet_id": 1, "light_state": red_light.LIGHT_RED}]}

    # Stopped for RED_HOLD_S (2.0 s) flips back to GREEN.
    t = 10.0
    for _ in range(int(round(red_light.RED_HOLD_S / 0.1))):
        t += 0.1
        node.step_red_light(line_d=-1.0, v=0.0, dt=0.1, now=t)
    assert not node.light_table.is_red(1)
    assert node.light_table.state[1] == red_light.LIGHT_GREEN
    assert math.isclose(sp.t_to_line_s, 2.0)


def test_loc_drop_service_window_duplicate_and_rewind(ros) -> None:
    sp = lost_loc.spec_from_catalog(CATALOG)
    node = ros.make(*MOD)
    assert node.loc_dropped(now=2.0) is False

    resp = _call(ros, node, "/scenario/inject/loc_drop", t=4.0)
    assert resp.success is True
    assert "4.00" in resp.message

    # Duplicate trigger rejected without extending the window.
    dup = _call(ros, node, "/scenario/inject/loc_drop", t=5.0)
    assert dup.success is False
    assert "already active" in dup.message

    # Active for [4.0, 4.0 + duration_s), inactive before and at/after end.
    assert node.loc_dropped(now=4.0) is True
    assert node.loc_dropped(now=4.0 + sp.duration_s - 0.01) is True
    assert node.loc_dropped(now=4.0 + sp.duration_s) is False

    # Backward clock jump clears armed state so a new episode can arm cleanly.
    ros.rewind(node, 0.0)
    assert node.loc_dropped(now=0.0) is False
    rearm = _call(ros, node, "/scenario/inject/loc_drop", t=1.0)
    assert rearm.success is True
    assert node.loc_dropped(now=1.5) is True


def test_node_clock_drives_injectors_without_explicit_now(ros) -> None:
    node = ros.make(*MOD)
    assert _call(ros, node, "/scenario/inject/cut_in", t=2.0).success is True
    assert _call(ros, node, "/scenario/inject/red_light", t=2.0).success is True
    assert _call(ros, node, "/scenario/inject/loc_drop", t=2.0).success is True

    node.now_ns = round(2.5 * 1e9)
    actor = node.cut_in_actor(ego_s=10.0, ego_v=5.0)
    assert actor is not None and math.isclose(actor["t_since_spawn"], 0.5)
    assert node.loc_dropped() is True
    node.step_red_light(line_d=-8.0, v=5.0, dt=0.02)
    assert node.light_table.is_red(1)

    node.now_ns = round(4.5 * 1e9)
    assert node.loc_dropped() is False
