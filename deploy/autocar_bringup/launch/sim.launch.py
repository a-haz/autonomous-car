# deploy/autocar_bringup/launch/sim.launch.py
"""Bicycle twin, scripted driver, simulated GNSS, simulated IMU and loc on a bare ROS 2 host.

No Isaac, no cage, no brain. Do not run it next to vehicle.launch.py: both start
loc_node.

loc_node gets /vehicle/wheel_odom from the twin, /sensors/gnss from
sim_gnss_node and /sensors/imu from sim_imu_node. sim_imu_node reads the true
motion from IMU_TRUTH_TOPIC, which the twin publishes only because this launch
asks for it. loc_backend:=gt passes the twin pose through instead and ignores
GNSS and IMU.

sim_driver_node publishes /vehicle/command. The drive_profile launch argument
selects standstill (default), straight or figure8. standstill keeps the twin
at the map origin, as this launch did before the driver existed. The simulated
gyro has a bias that the filter cannot observe at standstill, so its heading
drifts while the twin waits. After about two minutes loc can lose the pose at
drive-off (test_sim_imu_node.py). Prefer straight or figure8, or restart the
launch, rather than waiting a minute on standstill before the first motion.
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from autocar_bringup.launch_contract import DEFAULT_MAP, load_map_origin

IMU_TRUTH_TOPIC = "/sim/imu_truth"


def _setup(context, *args, **kwargs):
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    loc_backend = LaunchConfiguration("loc_backend").perform(context)
    drive_profile = LaunchConfiguration("drive_profile").perform(context)
    origin = load_map_origin(LaunchConfiguration("map").perform(context))

    common = {"use_sim_time": use_sim_time}
    origin_params = {"origin_lat_deg": origin.lat_deg, "origin_lon_deg": origin.lon_deg}
    return [
        Node(
            package="autocar_vehicle_interface",
            executable="sim_twin_node",
            parameters=[common, {"imu_truth_topic": IMU_TRUTH_TOPIC}],
        ),
        Node(
            package="autocar_vehicle_interface",
            executable="sim_driver_node",
            parameters=[common, {"profile": drive_profile}],
        ),
        Node(
            package="autocar_vehicle_interface",
            executable="sim_imu_node",
            parameters=[common, {"truth_topic": IMU_TRUTH_TOPIC}],
        ),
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
            DeclareLaunchArgument(
                "drive_profile",
                default_value="standstill",
                choices=["standstill", "straight", "figure8"],
            ),
            OpaqueFunction(function=_setup),
        ]
    )
