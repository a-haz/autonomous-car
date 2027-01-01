"""drive_profile core: exact match to the host-test command sequences. No ROS."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from autocar_ctrl.bicycle import L_TWIN
from autocar_vehicle_interface.drive_profile import (
    ACCEL_MPS2,
    DEFAULT_CENTERLINE,
    DT,
    FIGURE8,
    PROFILES,
    STANDSTILL,
    STRAIGHT,
    T_END,
    V_MPS,
    commands,
)

ROOT = Path(__file__).resolve().parents[3]
CENTERLINE = ROOT / "maps" / "figure8_v0" / "centerline.csv"


def _legacy_script(figure8: bool) -> list[tuple[float, float]]:
    """Copy of the pre-share formula from test_sim_twin_node._script (ba95ed9)."""
    with CENTERLINE.open(encoding="utf-8") as f:
        cl = np.array([[float(r[k]) for k in ("x", "y", "curvature")] for r in csv.DictReader(f)])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cl[:, 0]), np.diff(cl[:, 1])))])
    n_ramp = round(V_MPS / ACCEL_MPS2 / DT)
    out, dist = [], 0.0
    for k in range(round(T_END / DT)):
        kappa = float(np.interp(dist, s, cl[:, 2])) if figure8 else 0.0
        out.append((math.atan(L_TWIN * kappa), ACCEL_MPS2 if k < n_ramp else 0.0))
        dist += min(k * DT * ACCEL_MPS2, V_MPS) * DT
    return out


def test_defaults_and_centerline_match_the_checked_in_map() -> None:
    assert (DT, V_MPS, ACCEL_MPS2, T_END) == (0.02, 5.0, 1.0, 30.0)
    assert PROFILES == (STANDSTILL, STRAIGHT, FIGURE8)
    assert DEFAULT_CENTERLINE.resolve() == CENTERLINE.resolve()
    assert CENTERLINE.is_file()


def test_standstill_is_exact_zeros_for_the_legacy_length() -> None:
    legacy = [(0.0, 0.0)] * round(T_END / DT)
    got = commands(STANDSTILL)
    assert got == legacy
    assert len(got) == 1500


@pytest.mark.parametrize("figure8,profile", [(False, STRAIGHT), (True, FIGURE8)], ids=["straight", "figure8"])
def test_driving_profiles_match_the_legacy_host_test_script_exactly(figure8: bool, profile: str) -> None:
    legacy = _legacy_script(figure8)
    got = commands(profile)
    assert len(got) == len(legacy) == round(T_END / DT)
    assert got == legacy
    # Sanity: the straight run never steers; figure-8 does, and both ramp then cruise.
    steers = [s for s, _ in got]
    accels = [a for _, a in got]
    assert (max(map(abs, steers)) > 0.05) == figure8
    assert accels[0] == ACCEL_MPS2 and accels[-1] == 0.0


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="profile"):
        commands("spiral")
