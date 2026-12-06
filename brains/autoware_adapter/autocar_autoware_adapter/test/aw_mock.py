"""Plain objects shaped like autoware_planning_msgs / autoware_control_msgs (no ROS)."""
from __future__ import annotations

import math
from types import SimpleNamespace


def duration(t: float) -> SimpleNamespace:
    sec = int(math.floor(t))
    return SimpleNamespace(sec=sec, nanosec=int(round((t - sec) * 1e9)))


def quat(yaw: float) -> SimpleNamespace:
    return SimpleNamespace(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))


def point(t: float, x: float, y: float, yaw: float, v: float, a: float = 0.0, as_duration: bool = True):
    return SimpleNamespace(
        time_from_start=duration(t) if as_duration else t,
        pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=0.0), orientation=quat(yaw)),
        longitudinal_velocity_mps=v, lateral_velocity_mps=0.0, acceleration_mps2=a, heading_rate_rps=0.0,
        front_wheel_angle_rad=0.0, rear_wheel_angle_rad=0.0)


def control(steer: float, accel: float, velocity: float) -> SimpleNamespace:
    return SimpleNamespace(lateral=SimpleNamespace(steering_tire_angle=steer, steering_tire_rotation_rate=0.0),
                           longitudinal=SimpleNamespace(velocity=velocity, acceleration=accel, jerk=0.0))
