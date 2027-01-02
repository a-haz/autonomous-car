# deploy/autocar_bringup/launch/sim.launch.py
"""Bicycle twin, scripted driver or closed-loop Stanley, simulated GNSS/IMU and loc.

No Isaac, no cage. Do not run it next to vehicle.launch.py: both start loc_node.

loc_node gets /vehicle/wheel_odom from the twin, /sensors/gnss from
sim_gnss_node and /sensors/imu from sim_imu_node. sim_imu_node reads the true
motion from IMU_TRUTH_TOPIC, which the twin publishes only because this launch
asks for it. loc_backend:=gt passes the twin pose through instead and ignores
GNSS and IMU.

By default sim_driver_node publishes /vehicle/command. The drive_profile launch
argument selects standstill (default), straight or figure8. standstill keeps the
twin at the map origin, as this launch did before the driver existed. The
simulated gyro has a bias that the filter cannot observe at standstill, so its
heading drifts while the twin waits. After about two minutes loc can lose the
pose at drive-off (test_sim_imu_node.py). Prefer straight or figure8, or restart
the launch, rather than waiting a minute on standstill before the first motion.

closed_loop:=true turns the scripted driver off and instead starts Brain A's
centerline plan_node plus the shared stanley_pid_node. The controller reads
/localization/pose and /vehicle/state, takes /brains/a/trajectory from the
planner, and publishes /vehicle/command (no command gate in this launch). The
default stays false so existing standstill and open-loop launches are unchanged.
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from autocar_bringup.launch_contract import DEFAULT_MAP, MAPS_DIR, load_map_origin

IMU_TRUTH_TOPIC = "/sim/imu_truth"
TRAJ_TOPIC = "/brains/a/trajectory"
COMMAND_TOPIC = "/vehicle/command"


def _setup(context, *args, **kwargs):
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower() == "true"
    loc_backend = LaunchConfiguration("loc_backend").perform(context)
    drive_profile = LaunchConfiguration("drive_profile").perform(context)
    closed_loop = LaunchConfiguration("closed_loop").perform(context).lower() == "true"
    map_name = LaunchConfiguration("map").perform(context)
    origin = load_map_origin(map_name)

    common = {"use_sim_time": use_sim_time}
    origin_params = {"origin_lat_deg": origin.lat_deg, "origin_lon_deg": origin.lon_deg}
    nodes = [
        Node(
            package="autocar_vehicle_interface",
            executable="sim_twin_node",
            parameters=[common, {"imu_truth_topic": IMU_TRUTH_TOPIC}],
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
    if closed_loop:
        map_dir = MAPS_DIR / map_name
        nodes.extend(
            [
                Node(
                    package="autocar_plan",
                    executable="plan_node",
                    parameters=[
                        common,
                        {
                            "mode": "centerline",
                            "map_path": str(map_dir / "centerline.csv"),
                            "stop_lines_path": str(map_dir / "stop_lines.csv"),
                        },
                    ],
                ),
                Node(
                    package="autocar_ctrl",
                    executable="stanley_pid_node",
                    name="shared_ctrl",
                    remappings=[
                        ("~/trajectory", TRAJ_TOPIC),
                        ("~/command", COMMAND_TOPIC),
                    ],
                    parameters=[common],
                ),
            ]
        )
    else:
        nodes.append(
            Node(
                package="autocar_vehicle_interface",
                executable="sim_driver_node",
                parameters=[common, {"profile": drive_profile}],
            )
        )
    return nodes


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
            DeclareLaunchArgument(
                "closed_loop",
                default_value="false",
                choices=["true", "false"],
                description="If true, Stanley/PID tracks the figure-8 centerline from loc; no scripted driver.",
            ),
            OpaqueFunction(function=_setup),
        ]
    )
