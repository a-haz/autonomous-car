"""g0-unit: perc_source:=gt|trt in vehicle.launch.py (PR-07a). No ROS graph.

The launch file is parsed (ast), not executed: the host test step has no
ROS launch install. Rule, written before running:
- vehicle.launch.py declares the launch argument perc_source with default
  "gt", and its setup reads LaunchConfiguration("perc_source") into
  launch_perc_source, which hands the value to autocar_perc.make_backend,
- launch_perc_source maps the default and "gt" (any case or padding) to
  "gt", raises PercSourceUnavailable with TRT_UNAVAILABLE, the same message
  as make_backend, for "trt", and raises ValueError for anything else.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from autocar_perc.source import (TRT_UNAVAILABLE, PercSourceUnavailable, launch_perc_source, make_backend)

from autocar_bringup.launch_contract import validate_perc_source

LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "vehicle.launch.py"


def _tree() -> ast.Module:
    return ast.parse(LAUNCH.read_text())


def _name(f: ast.expr) -> str:
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def _declared_default(tree: ast.Module, arg: str) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _name(node.func) == "DeclareLaunchArgument":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == arg:
                for kw in node.keywords:
                    if kw.arg == "default_value" and isinstance(kw.value, ast.Constant):
                        return kw.value.value
    return None


def test_launch_declares_perc_source_default_gt() -> None:
    assert _declared_default(_tree(), "perc_source") == "gt"


def test_launch_setup_passes_perc_source_to_the_backend_check() -> None:
    setup = next(n for n in ast.walk(_tree()) if isinstance(n, ast.FunctionDef) and n.name == "_setup")
    calls = [n for n in ast.walk(setup) if isinstance(n, ast.Call) and _name(n.func) == "launch_perc_source"]
    assert len(calls) == 1
    reads = [n for n in ast.walk(calls[0]) if isinstance(n, ast.Call) and _name(n.func) == "LaunchConfiguration"]
    assert [r.args[0].value for r in reads] == ["perc_source"]


def test_default_and_gt_map_to_gt() -> None:
    default = _declared_default(_tree(), "perc_source")
    assert launch_perc_source(validate_perc_source(default)) == "gt"
    for raw in ("gt", " GT ", "Gt"):
        assert launch_perc_source(validate_perc_source(raw)) == "gt"


def test_trt_fails_with_the_backend_message() -> None:
    with pytest.raises(PercSourceUnavailable) as via_launch:
        launch_perc_source(validate_perc_source("trt"))
    with pytest.raises(PercSourceUnavailable) as via_backend:
        make_backend("trt")
    assert str(via_launch.value) == str(via_backend.value) == TRT_UNAVAILABLE


def test_other_values_rejected() -> None:
    for raw in ("both", "", "lidar"):
        with pytest.raises(ValueError, match="perc_source"):
            launch_perc_source(raw)
