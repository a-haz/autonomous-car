"""Brain A planner (PR-05 G1 centerline follower; PR-08 G4 Frenet lattice)."""
from __future__ import annotations

from autocar_plan.lattice_planner import LatticePlanner
from autocar_plan.simple_planner import CenterlinePlanner


def make_planner(mode: str = "centerline", *args, **kwargs):
    """Select Brain A planner by mode ('centerline' default, or 'lattice')."""
    if mode == "centerline":
        return CenterlinePlanner(*args, **kwargs)
    if mode == "lattice":
        return LatticePlanner(*args, **kwargs)
    raise ValueError(f"unknown planner mode: {mode!r}")


__all__ = ["CenterlinePlanner", "LatticePlanner", "make_planner"]
