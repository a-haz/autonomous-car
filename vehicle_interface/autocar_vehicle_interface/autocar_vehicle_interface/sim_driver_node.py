"""ROS 2 adapter around drive_profile. Simulation only.

Publishes autocar_msgs/VehicleCommand on /vehicle/command so the bicycle twin
has something to follow. vehicle.launch.py does not start it: a real car must
not take open-loop scripted commands.

The profile is one of drive_profile.PROFILES, selected by the profile parameter
(default standstill, which keeps the twin at the origin as the launch did
before this node existed). Commands go out at rate_hz (default 50 Hz, the twin
rate). After the finite profile ends the last sample is held, so a cruise stays
at speed and standstill stays stopped.

start_delay_s (default 0) keeps this node silent until that many seconds have
passed on the node clock after construction or a backward jump reset. The twin
therefore stays still until the first published command. The delay is simulation
only; the default of 0 keeps the previous immediate-start behavior.

Of VehicleCommand, steering_tire_angle_rad and accel_mps2 carry the profile.
source is "sim_driver", hold is false, gear is DRIVE, blinker is off, and seq
counts from zero. speed_ref_mps is the cruise speed of the profile.
"""
from __future__ import annotations

import math

import rclpy
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from autocar_loc.loc_node import _assign_stamp
from autocar_msgs.msg import VehicleCommand
from autocar_vehicle_interface.drive_profile import (
    DEFAULT_CENTERLINE,
    PROFILES,
    STANDSTILL,
    V_MPS,
    commands,
)
from autocar_vehicle_interface.sim_twin import RATE_HZ
from autocar_vehicle_interface.sim_twin_node import COMMAND_TOPIC

SOURCE = "sim_driver"
GEAR_DRIVE = 4  # autocar_msgs VehicleCommand GEAR_DRIVE
BLINKER_OFF = 0


def command_msg(
    stamp_ns: int,
    steer: float,
    accel: float,
    *,
    seq: int,
    speed_ref_mps: float = V_MPS,
) -> VehicleCommand:
    msg = VehicleCommand()
    _assign_stamp(msg.header, stamp_ns)
    msg.source = SOURCE
    msg.steering_tire_angle_rad = float(steer)
    msg.accel_mps2 = float(accel)
    msg.speed_ref_mps = float(speed_ref_mps)
    msg.gear = GEAR_DRIVE
    msg.blinker = BLINKER_OFF
    msg.hold = False
    msg.seq = int(seq) & 0xFFFFFFFF
    return msg


class SimDriverNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_driver_node")
        self.declare_parameter("rate_hz", RATE_HZ)
        self.declare_parameter("profile", STANDSTILL)
        self.declare_parameter("centerline_csv", str(DEFAULT_CENTERLINE))
        self.declare_parameter("duration_s", 30.0)
        self.declare_parameter("v_mps", V_MPS)
        self.declare_parameter("accel_mps2", 1.0)
        self.declare_parameter("start_delay_s", 0.0)

        profile = str(self.get_parameter("profile").value)
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")

        def f(name: str) -> float:
            return float(self.get_parameter(name).value)

        rate_hz = f("rate_hz")
        self._start_delay_s = f("start_delay_s")
        if not (math.isfinite(self._start_delay_s) and self._start_delay_s >= 0.0):
            raise ValueError(f"start_delay_s must be finite and >= 0, got {self._start_delay_s}")
        self._cmds = commands(
            profile,
            duration_s=f("duration_s"),
            dt=1.0 / rate_hz,
            v_mps=f("v_mps"),
            accel_mps2=f("accel_mps2"),
            centerline=self.get_parameter("centerline_csv").value,
        )
        self._speed_ref = f("v_mps") if profile != STANDSTILL else 0.0
        self._i = 0
        self._epoch_ns: int | None = None
        self._pub = self.create_publisher(VehicleCommand, COMMAND_TOPIC, 10)
        self.create_timer(1.0 / rate_hz, self._tick)
        self._jump_handler = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1), on_clock_change=False),
            post_callback=lambda _jump: self._reset(),
        )

    def _reset(self) -> None:
        self._i = 0
        self._epoch_ns = None

    def _tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if self._epoch_ns is None:
            self._epoch_ns = now_ns
        if (now_ns - self._epoch_ns) * 1e-9 + 1e-12 < self._start_delay_s:
            return
        if not self._cmds:
            steer, accel = 0.0, 0.0
        else:
            idx = min(self._i, len(self._cmds) - 1)
            steer, accel = self._cmds[idx]
        self._pub.publish(
            command_msg(
                now_ns,
                steer,
                accel,
                seq=self._i,
                speed_ref_mps=self._speed_ref,
            )
        )
        self._i += 1


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SimDriverNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
