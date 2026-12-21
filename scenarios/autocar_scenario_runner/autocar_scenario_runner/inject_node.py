"""ROS 2 scenario injector node (PR-08).

Exposes the three frozen Trigger services from scenarios/catalog.yaml:
  /scenario/inject/cut_in
  /scenario/inject/red_light
  /scenario/inject/loc_drop

Each service arms its pure-Python injector in cut_in.py, red_light.py, or
lost_loc.py at the node's clock time (self.get_clock().now()) using catalog
parameters. Duplicate triggers return success=False without altering state;
a backward clock jump (or explicit reset()) clears all armed injectors.
"""
from __future__ import annotations

import math
from pathlib import Path

import rclpy
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node
from std_srvs.srv import Trigger

from autocar_scenario_runner import cut_in, lost_loc, red_light

DEFAULT_CATALOG = Path(__file__).resolve().parents[3] / "scenarios" / "catalog.yaml"


class ScenarioInjectNode(Node):
    def __init__(self) -> None:
        super().__init__("scenario_inject_node")
        self.declare_parameter("catalog_path", str(DEFAULT_CATALOG))
        self.declare_parameter("lanelet_id", 1)
        catalog_path = Path(str(self.get_parameter("catalog_path").value))
        self._lanelet_id = int(self.get_parameter("lanelet_id").value)

        self._cut_in_spec = cut_in.spec_from_catalog(catalog_path)
        self._red_light_spec = red_light.spec_from_catalog(catalog_path)
        self._lost_loc_spec = lost_loc.spec_from_catalog(catalog_path)

        self._last_now = -math.inf
        self._cut_in_t0: float | None = None
        self._cut_in_spawn_s: float | None = None
        self._cut_in_v: float | None = None
        self.light_table = red_light.LightTable()
        self.light_table.set(self._lanelet_id, red_light.LIGHT_GREEN)
        self._red_light_t0: float | None = None
        self._red_light_inj: red_light.RedLightInjector | None = None
        self._loc_drop_t0: float | None = None
        self._loc_drop_until: float | None = None

        self._jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1)),
            post_callback=lambda _jump: self.reset(),
        )
        self.create_service(Trigger, self._cut_in_spec.inject, self._on_cut_in)
        self.create_service(Trigger, self._red_light_spec.inject, self._on_red_light)
        self.create_service(Trigger, self._lost_loc_spec.inject, self._on_loc_drop)

    def _now(self) -> float:
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self._last_now:
            self.reset()
        self._last_now = now
        return now

    def reset(self) -> None:
        """Clear all armed injectors (called on backward clock jump or new episode)."""
        self._cut_in_t0 = None
        self._cut_in_spawn_s = None
        self._cut_in_v = None
        self.light_table = red_light.LightTable()
        self.light_table.set(self._lanelet_id, red_light.LIGHT_GREEN)
        self._red_light_t0 = None
        self._red_light_inj = None
        self._loc_drop_t0 = None
        self._loc_drop_until = None
        self._last_now = -math.inf

    def _on_cut_in(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        now = self._now()
        if self._cut_in_t0 is not None:
            resp.success = False
            resp.message = f"cut_in already active since t={self._cut_in_t0:.2f}s"
            return resp
        self._cut_in_t0 = now
        self._cut_in_spawn_s = None
        self._cut_in_v = None
        sp = self._cut_in_spec
        resp.success = True
        resp.message = (
            f"cut_in armed at t={now:.2f}s "
            f"(lead_dx={sp.lead_dx}, v_rel={sp.v_rel}, lane_offset={sp.lane_offset})"
        )
        return resp

    def _on_red_light(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        now = self._now()
        if self._red_light_inj is not None:
            resp.success = False
            resp.message = f"red_light already active since t={self._red_light_t0:.2f}s"
            return resp
        self._red_light_t0 = now
        self._red_light_inj = red_light.RedLightInjector(
            self.light_table, self._lanelet_id, self._red_light_spec.t_to_line_s
        )
        resp.success = True
        resp.message = (
            f"red_light armed at t={now:.2f}s "
            f"(lanelet_id={self._lanelet_id}, t_to_line_s={self._red_light_spec.t_to_line_s})"
        )
        return resp

    def _on_loc_drop(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        now = self._now()
        if self._loc_drop_t0 is not None:
            resp.success = False
            resp.message = f"loc_drop already active since t={self._loc_drop_t0:.2f}s"
            return resp
        self._loc_drop_t0 = now
        self._loc_drop_until = now + self._lost_loc_spec.duration_s
        resp.success = True
        resp.message = (
            f"loc_drop armed at t={now:.2f}s for {self._lost_loc_spec.duration_s:.2f}s"
        )
        return resp

    def cut_in_actor(self, ego_s: float, ego_v: float, now: float | None = None) -> dict | None:
        """Current cut-in actor state in Frenet lane coords, or None if not armed."""
        t = self._now() if now is None else float(now)
        if self._cut_in_t0 is None or t < self._cut_in_t0:
            return None
        sp = self._cut_in_spec
        if self._cut_in_spawn_s is None:
            self._cut_in_spawn_s = float(ego_s) + sp.lead_dx
            self._cut_in_v = max(0.0, float(ego_v) + sp.v_rel)
        dt = t - self._cut_in_t0
        return {
            "classification": cut_in.CLASS_CAR,
            "s": self._cut_in_spawn_s + self._cut_in_v * dt,
            "d": cut_in.lateral_offset(dt, sp.lane_offset),
            "v": self._cut_in_v,
            "length": cut_in.ACTOR_L,
            "width": cut_in.ACTOR_W,
            "height": cut_in.ACTOR_H,
            "t_since_spawn": dt,
        }

    def step_red_light(self, line_d: float, v: float, dt: float, now: float | None = None) -> dict:
        """Advance the armed RedLightInjector (if any) and return the /map/lights dict."""
        t = self._now() if now is None else float(now)
        if self._red_light_inj is not None:
            self._red_light_inj.update(t, line_d, v, dt)
        return self.light_table.msg()

    def loc_dropped(self, now: float | None = None) -> bool:
        """True while the node clock is inside the armed loc_drop window."""
        t = self._now() if now is None else float(now)
        if self._loc_drop_t0 is None or self._loc_drop_until is None:
            return False
        return self._loc_drop_t0 <= t < self._loc_drop_until


def main() -> None:
    rclpy.init()
    node = ScenarioInjectNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
