"""closest_frenet lives in autocar_ctrl, and autocar_ctrl does not depend on autocar_plan (D20)."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import autocar_ctrl
from autocar_ctrl.frenet import closest_frenet

ROOT = Path(__file__).resolve().parents[4]
CTRL = ROOT / "brains" / "modular" / "autocar_ctrl"


def _line(n: int = 21, y: float = 0.0, yaw: float = 0.0, v: float = 5.0) -> np.ndarray:
    return np.array([(0.1 * k, 0.5 * k, y, yaw, v) for k in range(n)], dtype=np.float64)


def test_closest_frenet_sign_and_reference_speed() -> None:
    traj = _line()
    e, th, vref, pyaw = closest_frenet((3.0, 0.4, 0.0), traj)
    assert e < 0.0 and math.isclose(abs(e), 0.4, abs_tol=1e-9)  # path is to the right
    e, th, vref, pyaw = closest_frenet((3.0, -0.4, 0.0), traj)
    assert e > 0.0 and math.isclose(e, 0.4, abs_tol=1e-9)  # path is to the left
    assert math.isclose(th, 0.0, abs_tol=1e-9)
    assert math.isclose(vref, 5.0, abs_tol=1e-9)
    assert math.isclose(pyaw, 0.0, abs_tol=1e-9)
    # Heading error is path yaw minus vehicle yaw.
    _, th, _, _ = closest_frenet((3.0, 0.0, 0.2), traj)
    assert math.isclose(th, -0.2, abs_tol=1e-9)


def test_closest_frenet_interpolates_between_points_and_handles_endpoints() -> None:
    traj = np.array([(0.0, 0.0, 0.0, 0.0, 2.0), (0.1, 1.0, 0.0, 0.0, 4.0), (0.2, 2.0, 0.0, 0.0, 6.0)])
    _, _, vref, _ = closest_frenet((0.5, 0.1, 0.0), traj)
    assert math.isclose(vref, 3.0, abs_tol=1e-9)
    # Before the start and past the end, the nearest endpoint segment is used.
    e0, _, v0, _ = closest_frenet((-1.0, 0.3, 0.0), traj)
    assert math.isclose(e0, -0.3, abs_tol=1e-9) and math.isclose(v0, 2.0, abs_tol=1e-9)
    e1, _, v1, _ = closest_frenet((3.0, 0.3, 0.0), traj)
    assert math.isclose(e1, -0.3, abs_tol=1e-9) and math.isclose(v1, 6.0, abs_tol=1e-9)


def test_autocar_ctrl_reexports_and_plan_keeps_compatible_import() -> None:
    assert autocar_ctrl.closest_frenet is closest_frenet
    from autocar_plan import simple_planner
    assert simple_planner.closest_frenet is closest_frenet


_BLOCK_PLAN = """
import os
import sys

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "autocar_plan" or name.startswith("autocar_plan."):
            raise ImportError("autocar_plan blocked: " + name)
        return None

sys.meta_path.insert(0, _Block())
# Host has no ROS 2: use the same rclpy stand-in the pytest ros fixture installs.
sys.path.insert(0, os.environ["AUTOCAR_ROOT"])
import tests.conftest as _conftest

for _name, _module in _conftest._fake_modules().items():
    sys.modules[_name] = _module

import autocar_ctrl
import autocar_ctrl.frenet
import autocar_ctrl.stanley
import autocar_ctrl.stanley_pid_node
from autocar_ctrl import closest_frenet
assert not any(m == "autocar_plan" or m.startswith("autocar_plan.") for m in sys.modules)
print("isolated-ok", closest_frenet.__module__)
"""


def test_autocar_ctrl_imports_without_autocar_plan() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(CTRL)
    env["AUTOCAR_ROOT"] = str(ROOT)
    proc = subprocess.run([sys.executable, "-c", _BLOCK_PLAN], cwd=str(CTRL), env=env,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "isolated-ok autocar_ctrl.frenet" in proc.stdout


def _depends(pkg_xml: Path) -> set[str]:
    root = ET.parse(pkg_xml).getroot()
    tags = ("depend", "exec_depend", "build_depend", "build_export_depend", "run_depend")
    return {el.text.strip() for tag in tags for el in root.findall(tag) if el.text}


def test_package_manifests_are_acyclic() -> None:
    ctrl = _depends(CTRL / "package.xml")
    plan = _depends(ROOT / "brains" / "modular" / "autocar_plan" / "package.xml")
    assert "autocar_plan" not in ctrl
    assert "autocar_ctrl" in plan
    # Walk declared autocar_* dependencies from autocar_ctrl; autocar_plan must not be reachable.
    manifests = {p.parent.name: p for p in ROOT.glob("*/*/package.xml")}
    seen, stack = set(), ["autocar_ctrl"]
    while stack:
        name = stack.pop()
        if name in seen or name not in manifests:
            continue
        seen.add(name)
        stack.extend(d for d in _depends(manifests[name]) if d.startswith("autocar_"))
    assert "autocar_plan" not in seen
