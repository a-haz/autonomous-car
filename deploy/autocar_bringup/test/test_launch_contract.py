"""g0-unit: launch argument contract. No ROS graph required."""

from __future__ import annotations

import pytest

from autocar_bringup.launch_contract import (
    ALWAYS_ON,
    command_topics,
    overlay_package,
    validate_brain,
    validate_perc_source,
)


def test_brains_accepted() -> None:
    for raw in ("a", "B", "c", "none", "NONE"):
        validate_brain(raw)


def test_brain_rejected() -> None:
    with pytest.raises(ValueError, match="active_brain"):
        validate_brain("D")


def test_perc_accepted() -> None:
    assert validate_perc_source("GT") == "gt"
    assert validate_perc_source("trt") == "trt"


def test_perc_rejected() -> None:
    with pytest.raises(ValueError, match="perc_source"):
        validate_perc_source("both")


def test_stanley_remaps_per_brain() -> None:
    assert command_topics("A") == ("/brains/a/trajectory", "/brains/a/command")
    assert command_topics("C") == ("/brains/c/trajectory", "/brains/c/command")
    assert command_topics("NONE") == ("/brains/none/trajectory", "/brains/none/command")


def test_overlay_is_exactly_one() -> None:
    assert overlay_package("A") == "autocar_plan"
    assert overlay_package("B") == "autocar_autoware_adapter"
    assert overlay_package("C") == "autocar_alpamayo_adapter"
    assert overlay_package("NONE") is None


def test_cage_is_always_on() -> None:
    assert "autocar_supervisor" in ALWAYS_ON
    assert "autocar_command_gate" in ALWAYS_ON
    assert "autocar_ctrl" in ALWAYS_ON
    assert "autocar_loc" in ALWAYS_ON
    assert "autocar_occ" in ALWAYS_ON


import ast
from pathlib import Path

from autocar_bringup.launch_contract import DEFAULT_MAP, MapOrigin, load_map_origin

LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "vehicle.launch.py"


def test_load_figure8_origin() -> None:
    origin = load_map_origin(DEFAULT_MAP)
    assert origin == MapOrigin(lat_deg=35.0, lon_deg=135.0, alt_m=0.0)


def test_load_map_origin_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_map_origin("nonexistent_map", maps_dir=tmp_path)


@pytest.mark.parametrize("bad_name", ("", "   ", "../figure8_v0", "a/b", "."))
def test_load_map_origin_rejects_bad_map_name(tmp_path: Path, bad_name: str) -> None:
    with pytest.raises(ValueError, match="invalid map name"):
        load_map_origin(bad_name, maps_dir=tmp_path)


@pytest.mark.parametrize(
    "content",
    [
        "lat_deg: 90.1\nlon_deg: 0.0\n",
        "lat_deg: -90.1\nlon_deg: 0.0\n",
        "lat_deg: 0.0\nlon_deg: 180.1\n",
        "lat_deg: 0.0\nlon_deg: -180.1\n",
        "lat_deg: nan\nlon_deg: 0.0\n",
        "lat_deg: inf\nlon_deg: 0.0\n",
        "lat_deg: 35.0\nlon_deg: -inf\n",
        "lat_deg: true\nlon_deg: 135.0\n",
        "lat_deg: 35.0\nlon_deg: false\n",
        "lat_deg: '35.0'\nlon_deg: 135.0\n",
        "lat_deg: 35.0\n",
        "lon_deg: 135.0\n",
        "lat_deg: 35.0\nlon_deg: 135.0\nalt_m: nan\n",
        "lat_deg: 35.0\nlon_deg: 135.0\nalt_m: true\n",
        "not_a_key_value_line\n",
    ],
)
def test_load_map_origin_rejects_invalid_files(tmp_path: Path, content: str) -> None:
    map_dir = tmp_path / "bad_map"
    map_dir.mkdir()
    (map_dir / "origin.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_map_origin("bad_map", maps_dir=tmp_path)


def test_vehicle_launch_passes_map_origin_only_to_loc_node() -> None:
    tree = ast.parse(LAUNCH.read_text(encoding="utf-8"))

    # Verify DeclareLaunchArgument("map", default_value=DEFAULT_MAP) exists.
    map_decls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DeclareLaunchArgument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "map"
    ]
    assert len(map_decls) == 1

    # Inspect every Node(...) call in _setup: only loc_node receives origin_lat_deg / origin_lon_deg.
    setup = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_setup")
    node_calls = [
        n
        for n in ast.walk(setup)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "Node"
    ]
    by_exec: dict[str, ast.expr] = {}
    for call in node_calls:
        kw = {k.arg: k.value for k in call.keywords}
        exe = kw["executable"].value
        by_exec[f"{kw['package'].value}:{exe}"] = kw["parameters"]

    assert "autocar_loc:loc_node" in by_exec
    loc_params_src = ast.unparse(by_exec["autocar_loc:loc_node"])
    assert "origin_lat_deg" in loc_params_src
    assert "origin_lon_deg" in loc_params_src
    assert "origin.lat_deg" in loc_params_src
    assert "origin.lon_deg" in loc_params_src

    for key, params_expr in by_exec.items():
        if key == "autocar_loc:loc_node":
            continue
        src = ast.unparse(params_expr)
        assert "origin_lat_deg" not in src
        assert "origin_lon_deg" not in src
