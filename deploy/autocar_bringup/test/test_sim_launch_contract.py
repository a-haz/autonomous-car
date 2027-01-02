"""g0-unit: sim.launch.py contract. No ROS graph.

The launch file is executed with stand-ins for launch and launch_ros that only
record their arguments, so the checks see the values each node would get.
"""
from __future__ import annotations

import ast
import re
import runpy
import sys
import types
from pathlib import Path

import pytest
from autocar_bringup.launch_contract import DEFAULT_MAP, MAPS_DIR, load_map_origin
from tests.conftest import ros  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
BRINGUP = ROOT / "deploy" / "autocar_bringup"
LAUNCH = BRINGUP / "launch" / "sim.launch.py"
TWIN = ("autocar_vehicle_interface", "sim_twin_node")
DRIVER = ("autocar_vehicle_interface", "sim_driver_node")
GNSS = ("autocar_vehicle_interface", "sim_gnss_node")
IMU = ("autocar_vehicle_interface", "sim_imu_node")
LOC = ("autocar_loc", "loc_node")
PLAN = ("autocar_plan", "plan_node")
CTRL = ("autocar_ctrl", "stanley_pid_node")
PACKAGE_DIRS = {
    "autocar_vehicle_interface": ROOT / "vehicle_interface" / "autocar_vehicle_interface",
    "autocar_loc": ROOT / "brains" / "modular" / "autocar_loc",
    "autocar_plan": ROOT / "brains" / "modular" / "autocar_plan",
    "autocar_ctrl": ROOT / "brains" / "modular" / "autocar_ctrl",
}
NODE_CLASSES = {
    TWIN: "SimTwinNode",
    DRIVER: "SimDriverNode",
    GNSS: "SimGnssNode",
    IMU: "SimImuNode",
    LOC: "LocNode",
    PLAN: "PlanNode",
    CTRL: "StanleyPidNode",
}
CI_COLCON_SET = {"autocar_msgs", "autocar_bringup", "autocar_supervisor", "autocar_command_gate", "autocar_watchdog",
                 "autocar_mcu_bridge", "autocar_occ"}
OPEN_LOOP = {TWIN, DRIVER, GNSS, IMU, LOC}
CLOSED_LOOP = {TWIN, GNSS, IMU, LOC, PLAN, CTRL}


class _Record:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args, self.kwargs = args, kwargs


class _LaunchConfiguration(_Record):
    def perform(self, context: dict[str, str]) -> str:
        return context[self.args[0]]


@pytest.fixture
def description(monkeypatch: pytest.MonkeyPatch) -> list[_Record]:
    names = {
        "launch": ("LaunchDescription",),
        "launch.actions": ("DeclareLaunchArgument", "OpaqueFunction", "SetEnvironmentVariable"),
        "launch_ros": (),
        "launch_ros.actions": ("Node",),
    }
    for name, classes in names.items():
        module = types.ModuleType(name)
        for cls in classes:
            setattr(module, cls, type(cls, (_Record,), {}))
        monkeypatch.setitem(sys.modules, name, module)
    substitutions = types.ModuleType("launch.substitutions")
    substitutions.LaunchConfiguration = _LaunchConfiguration
    monkeypatch.setitem(sys.modules, "launch.substitutions", substitutions)
    return runpy.run_path(str(LAUNCH))["generate_launch_description"]().args[0]


def _of(description: list[_Record], kind: str) -> list[_Record]:
    return [a for a in description if type(a).__name__ == kind]


def _defaults(description: list[_Record]) -> dict[str, str]:
    return {a.args[0]: a.kwargs["default_value"] for a in _of(description, "DeclareLaunchArgument")}


def _node_actions(description: list[_Record], **overrides: str) -> list[_Record]:
    context = {**_defaults(description), **overrides}
    out: list[_Record] = []
    for action in _of(description, "OpaqueFunction"):
        out.extend(action.kwargs["function"](context))
    return out


def _nodes(description: list[_Record], **overrides: str) -> dict[tuple[str, str], dict[str, object]]:
    """Parameters of every started node, by (package, executable)."""
    out = {}
    for node in _node_actions(description, **overrides):
        params: dict[str, object] = {}
        for block in node.kwargs["parameters"]:
            params.update(block)
        out[(node.kwargs["package"], node.kwargs["executable"])] = params
    return out


def test_arguments_and_defaults(description) -> None:
    # No node in this launch publishes /clock, so sim time by default would stop every timer.
    # drive_profile defaults to standstill so existing standstill launches stay still.
    # closed_loop defaults to false so the scripted driver path is unchanged.
    assert _defaults(description) == {
        "use_sim_time": "false",
        "map": DEFAULT_MAP,
        "loc_backend": "ekf",
        "drive_profile": "standstill",
        "closed_loop": "false",
    }


def test_starts_the_twin_the_driver_the_sensor_producers_and_loc(description) -> None:
    assert set(_nodes(description)) == OPEN_LOOP


def test_closed_loop_starts_plan_and_stanley_instead_of_the_driver(description) -> None:
    nodes = _nodes(description, closed_loop="true")
    assert set(nodes) == CLOSED_LOOP
    assert DRIVER not in nodes
    map_dir = MAPS_DIR / DEFAULT_MAP
    assert nodes[PLAN]["mode"] == "centerline"
    assert nodes[PLAN]["map_path"] == str(map_dir / "centerline.csv")
    assert nodes[PLAN]["stop_lines_path"] == str(map_dir / "stop_lines.csv")
    ctrl = next(n for n in _node_actions(description, closed_loop="true")
                if (n.kwargs["package"], n.kwargs["executable"]) == CTRL)
    assert ctrl.kwargs["name"] == "shared_ctrl"
    assert ctrl.kwargs["remappings"] == [
        ("~/trajectory", "/brains/a/trajectory"),
        ("~/command", "/vehicle/command"),
    ]


def test_gnss_and_loc_share_the_loaded_map_origin(description) -> None:
    origin = load_map_origin(DEFAULT_MAP)
    nodes = _nodes(description)
    for key in (GNSS, LOC):
        assert (nodes[key]["origin_lat_deg"], nodes[key]["origin_lon_deg"]) == (origin.lat_deg, origin.lon_deg)
    assert nodes[GNSS]["origin_alt_m"] == origin.alt_m
    assert not any(name.startswith("origin") for key in (TWIN, DRIVER, IMU) for name in nodes[key])
    with pytest.raises(FileNotFoundError):
        _nodes(description, map="no_such_map")


def test_sim_time_loc_backend_and_drive_profile_reach_the_nodes(description) -> None:
    assert [p["use_sim_time"] for p in _nodes(description).values()] == [False] * 5
    assert [p["use_sim_time"] for p in _nodes(description, use_sim_time="True").values()] == [True] * 5
    assert _nodes(description)[LOC]["backend"] == "ekf"
    assert _nodes(description, loc_backend="gt")[LOC]["backend"] == "gt"
    assert _nodes(description)[DRIVER]["profile"] == "standstill"
    assert _nodes(description, drive_profile="figure8")[DRIVER]["profile"] == "figure8"
    assert all(p["use_sim_time"] is True for p in _nodes(description, closed_loop="true", use_sim_time="True").values())


def test_imu_reads_the_truth_topic_of_the_twin_and_feeds_loc(description, ros) -> None:
    params = _nodes(description)
    twin, imu, loc = (ros.make(".".join(key), NODE_CLASSES[key], **params[key]) for key in (TWIN, IMU, LOC))
    (truth_topic,) = imu.subs
    assert truth_topic in twin.sent
    assert list(imu.sent) == ["/sensors/imu"] and "/sensors/imu" in loc.subs
    # Only the noisy samples reach loc_node.
    assert truth_topic not in loc.subs


def test_driver_publishes_the_command_the_twin_subscribes_to(description, ros) -> None:
    params = _nodes(description)
    twin = ros.make(".".join(TWIN), NODE_CLASSES[TWIN], **params[TWIN])
    driver = ros.make(".".join(DRIVER), NODE_CLASSES[DRIVER], **params[DRIVER])
    assert list(driver.sent) == ["/vehicle/command"]
    assert "/vehicle/command" in twin.subs
    assert "/vehicle/state" in twin.sent


def test_closed_loop_controller_publishes_the_command_the_twin_subscribes_to(description, ros) -> None:
    params = _nodes(description, closed_loop="true")
    twin = ros.make(".".join(TWIN), NODE_CLASSES[TWIN], **params[TWIN])
    ctrl = ros.make(".".join(CTRL), NODE_CLASSES[CTRL], **params[CTRL])
    plan = ros.make(".".join(PLAN), NODE_CLASSES[PLAN], **params[PLAN])
    assert "/localization/pose" in ctrl.subs and "/vehicle/state" in ctrl.subs
    assert "~/trajectory" in ctrl.subs and list(ctrl.sent) == ["~/command"]
    assert list(plan.sent)[:1] == ["/brains/a/trajectory"]
    assert "/vehicle/command" in twin.subs


def test_every_node_exists_and_declares_the_parameters_it_gets(description, ros) -> None:
    for closed_loop in ("false", "true"):
        for (package, executable), params in _nodes(description, closed_loop=closed_loop).items():
            entry = f"{executable} = {package}.{executable}:main"
            assert entry in (PACKAGE_DIRS[package] / "setup.py").read_text(encoding="utf-8")
            node = ros.make(f"{package}.{executable}", NODE_CLASSES[(package, executable)], **params)
            assert set(params) <= set(node.params)


def test_simulated_topics_stay_on_this_machine(description) -> None:
    env = {a.kwargs["name"]: a.kwargs["value"] for a in _of(description, "SetEnvironmentVariable")}
    assert env == {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}


def test_launch_files_are_installed() -> None:
    tree = ast.parse((BRINGUP / "setup.py").read_text(encoding="utf-8"))
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert {"launch/" + p.name for p in (BRINGUP / "launch").glob("*.launch.py")} <= strings


def test_bringup_declares_no_package_outside_the_ci_build() -> None:
    """colcon stops on a workspace dependency that is not selected, and CI selects only CI_COLCON_SET."""
    text = (BRINGUP / "package.xml").read_text(encoding="utf-8")
    declared = set(re.findall(r"<\w*depend>\s*(autocar_\w+)\s*</", text))
    assert declared <= CI_COLCON_SET


def test_vehicle_launch_is_unchanged_by_closed_loop() -> None:
    text = (BRINGUP / "launch" / "vehicle.launch.py").read_text(encoding="utf-8")
    assert "closed_loop" not in text and "sim_driver" not in text and "drive_profile" not in text
