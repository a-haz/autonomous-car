# deploy/autocar_bringup/launch/sim.launch.py
"""Bicycle twin, simulated GNSS and loc on a bare ROS 2 host. No Isaac, no cage, no brain.

Do not run it next to vehicle.launch.py: both start loc_node.

loc_node gets /vehicle/wheel_odom from the twin and /sensors/gnss from
sim_gnss_node. Nothing here publishes /sensors/imu, so its ekf backend assumes
zero acceleration and zero yaw rate. That holds at standstill. Once the twin
moves, loc misses its error bounds, and in turns it can lose the pose and ask
for a supervisor HOLD (test_sim_twin_node.py). loc_backend:=gt passes the twin
pose through instead and ignores GNSS.

Nothing here publishes /vehicle/command, so the twin stands at the map origin
until something else does.
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from autocar_bringup.launch_contract import DEFAULT_MAP, load_map_origin


def _setup(context, *args, **kwargs):
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    loc_backend = LaunchConfiguration("loc_backend").perform(context)
    origin = load_map_origin(LaunchConfiguration("map").perform(context))

    common = {"use_sim_time": use_sim_time}
    origin_params = {"origin_lat_deg": origin.lat_deg, "origin_lon_deg": origin.lon_deg}
    return [
        Node(package="autocar_vehicle_interface", executable="sim_twin_node", parameters=[common]),
        Node(
            package="autocar_vehicle_interface",
            executable="sim_gnss_node",
            parameters=[common, origin_params, {"origin_alt_m": origin.alt_m}],
        ),
        Node(
            package="autocar_loc",
            executable="loc_node",
            parameters=[common, origin_params, {"backend": loc_backend}],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            # Simulated sensors must not reach a car on the same network.
            SetEnvironmentVariable(name="ROS_AUTOMATIC_DISCOVERY_RANGE", value="LOCALHOST"),
            # Wall time by default: no node here publishes /clock, and without it the timers never fire.
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("map", default_value=DEFAULT_MAP),
            DeclareLaunchArgument("loc_backend", default_value="ekf", choices=["ekf", "gt"]),
            OpaqueFunction(function=_setup),
        ]
    )
