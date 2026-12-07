"""G4c contract stub for Brain C. No GPU, no Alpamayo weights, no ROS.

Follows the Reference Code section 5 sketch in docs/design.md, with what the
sketch only describes in prose made concrete:

- AlpamayoAdapter.infer runs the finite-difference step: the published v, a
  and kappa come from the 64 ego waypoints (x, y, R_rot) through R_to_yaw, not
  from whatever the backend wrote into them. v_k = |p_{k+1} - p_k| / dt,
  a_k = (v_{k+1} - v_k) / dt, kappa_k = wrap(yaw_{k+1} - yaw_k) / |p_{k+1} - p_k|,
  and the last point copies the previous v, a and kappa.
- A missing camera (key absent or None) becomes a black frame and marks the
  result degraded instead of raising.
- ego_hist must hold exactly 16 (x, y, yaw) waypoints, otherwise ValueError.
- The student and offboard10b backends raise NotImplementedError.

AlpamayoAdapter sits in this module, as in the sketch, so the stub needs no
cross-package dependency. autocar_alpamayo_adapter stays the place for the
ROS node (camera subscriptions, history buffer, /brains/c/trajectory).
"""
from __future__ import annotations

import math

N = 64
DT = 0.1
HORIZON = 6.4
HIST_N = 16
V_STUB_MAX = 4.0
CAMERAS = ("wide", "long", "sl", "sr")
# Phase 0 SIL cameras are 1280x720 (design.md sensor table); rgb8 when no
# other frame gives the size.
CAM_W, CAM_H, CAM_CH = 1280, 720, 3

Rot = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def wrap(a: float) -> float:
    """Angle in [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_to_R(yaw: float) -> Rot:
    """Yaw (rad) to 3x3 R_rot, z-up. The wire carries (x, y, yaw); R_rot is derived."""
    c, s = math.cos(yaw), math.sin(yaw)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def R_to_yaw(R) -> float:
    return math.atan2(R[1][0], R[0][0])


def stub_trajectory(v: float, yaw: float, stamp_s: float, reason: str = "stub:hold_heading") -> dict:
    """Straight rollout in ego (+x). `yaw` is the last ego-history heading, used for the map offset only."""
    pts = []
    c, s = math.cos(yaw), math.sin(yaw)
    R0 = yaw_to_R(0.0)
    for k in range(N):
        t = k * DT
        x_ego = v * t
        pts.append({"t": t, "x_ego": x_ego, "y_ego": 0.0, "z_ego": 0.0, "yaw_ego": 0.0, "R_rot": R0,
                    "x_map_off": x_ego * c, "y_map_off": x_ego * s, "v": v, "a": 0.0, "kappa": 0.0})
    return {"stamp_s": stamp_s, "frame_id": "base_link", "source": "C", "points": pts, "reasoning": reason}


def finite_diff(points: list[dict], dt: float = DT) -> list[dict]:
    """TrajectoryPoint fields from (t, x_ego, y_ego, z_ego, R_rot) only."""
    n = len(points)
    if n < 2:
        raise ValueError(f"finite difference needs at least 2 waypoints, got {n}")
    xs = [float(p["x_ego"]) for p in points]
    ys = [float(p["y_ego"]) for p in points]
    yaws = [R_to_yaw(p["R_rot"]) for p in points]
    ds = [math.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k]) for k in range(n - 1)]
    v = [d / dt for d in ds] + [ds[-1] / dt]
    a = [(v[k + 1] - v[k]) / dt for k in range(n - 1)]
    a.append(a[-1])
    kappa = [0.0 if ds[k] < 1e-9 else wrap(yaws[k + 1] - yaws[k]) / ds[k] for k in range(n - 1)]
    kappa.append(kappa[-1])
    return [{"t": float(p["t"]), "x_ego": xs[k], "y_ego": ys[k], "z_ego": float(p.get("z_ego", 0.0)),
             "yaw_ego": yaws[k], "R_rot": p["R_rot"], "v": v[k], "a": a[k], "kappa": kappa[k]}
            for k, p in enumerate(points)]


def rows(traj: dict, ego_pose: tuple[float, float, float] | None = None) -> list[tuple[float, float, float, float, float]]:
    """(t, x, y, yaw, v) rows: ego frame, or map frame when the ego pose (x, y, yaw) is given."""
    out = []
    for p in traj["points"]:
        x, y, yaw = p["x_ego"], p["y_ego"], p["yaw_ego"]
        if ego_pose is not None:
            ex, ey, eyaw = ego_pose
            c, s = math.cos(eyaw), math.sin(eyaw)
            x, y, yaw = ex + c * x - s * y, ey + s * x + c * y, wrap(eyaw + yaw)
        out.append((p["t"], x, y, yaw, p["v"]))
    return out


class AlpamayoAdapter:
    """Official 10B, student TRT, or stub: same outputs. Never publishes /vehicle/command."""

    def __init__(self, backend: str = "stub") -> None:
        if backend not in {"stub", "student", "offboard10b"}:
            raise ValueError(f"unknown Brain C backend {backend!r}")
        self.backend = backend

    @staticmethod
    def frames(images: dict | None) -> tuple[dict[str, bytes], list[str]]:
        """The four Alpamayo 1 cameras, black frames for the missing ones."""
        images = images or {}
        present = {k: bytes(images[k]) for k in CAMERAS if images.get(k) is not None}
        missing = [k for k in CAMERAS if k not in present]
        size = len(next(iter(present.values()))) if present else CAM_W * CAM_H * CAM_CH
        return {k: present.get(k, bytes(size)) for k in CAMERAS}, missing

    def infer(self, images: dict | None, ego_hist: list[tuple[float, float, float]], v: float, stamp_s: float) -> dict:
        if len(ego_hist) != HIST_N:
            raise ValueError(f"Alpamayo 1 requires exactly {HIST_N} ego-history waypoints, got {len(ego_hist)}")
        frames, missing = self.frames(images)  # what a real backend gets; the stub ignores them
        # The official loader wants R_rot; convert at this boundary. The ABI in is (x, y, yaw) only.
        r_hist = [(x, y, yaw_to_R(yaw)) for x, y, yaw in ego_hist]
        if self.backend == "stub":
            raw = stub_trajectory(v=min(v, V_STUB_MAX), yaw=R_to_yaw(r_hist[-1][2]), stamp_s=stamp_s)
        elif self.backend == "student":
            raise NotImplementedError("load TensorRT student in G4c+")
        else:
            raise NotImplementedError("pc73 10GbE/localhost service")
        return {"stamp_s": stamp_s, "frame_id": "base_link", "source": "C", "points": finite_diff(raw["points"]),
                "reasoning": raw["reasoning"], "degraded": bool(missing), "missing_cameras": missing}
