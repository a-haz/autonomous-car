"""ROS 2 adapter around sim_twin.SimTwin. Simulation only.

Subscribes to /vehicle/command (autocar_msgs/VehicleCommand, the command gate's
output) and publishes the true pose of the bicycle twin as nav_msgs/Odometry on
/vehicle/wheel_odom. It also publishes autocar_msgs/VehicleState on
/vehicle/state, the body kinematics the gate and the brains read. It takes the
place of the vehicle interface, so vehicle.launch.py does not start it.

Of the command, steering_tire_angle_rad and accel_mps2 are applied. hold is not
interpreted, because the gate already writes the braking of a hold into
accel_mps2. speed_ref_mps, gear and blinker have no effect: the model has no
speed loop and does not reverse.

pose.pose is the true pose of base_link (rear axle) in map, not drifting
odometry, because sim_gnss_node and loc_node's gt backend read ground truth
from it. twist.twist is in base_link: true speed and yaw rate, without noise.
The stamp is the time of the model state.

VehicleState carries the same stamp: speed, yaw rate, applied steer, the
acceleration of the last step, gear DRIVE, and the safety flags clear (mcu_ok
true, no e-stop, no RC override, no collision). There is no MCU in this sim.

With imu_truth_topic set, every pose comes with a noise-free sensor_msgs/Imu on
that topic: yaw rate and longitudinal acceleration of the step that led to it.
It is the input of sim_imu_node, not a sensor. By default nothing is published.
"""
from __future__ import annotations

import rclpy
from nav_msgs.msg import Odometry
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu

from autocar_ctrl.bicycle import BicycleParams, BicycleState
from autocar_loc.loc_node import WHEEL_ODOM_TOPIC, _assign_stamp, _build_odom_msg
from autocar_loc.pose import FRAME_ID, PoseEstimate
from autocar_msgs.msg import VehicleCommand, VehicleState
from autocar_vehicle_interface.imu_sim import ImuSample
from autocar_vehicle_interface.sim_imu_node import imu_msg
from autocar_vehicle_interface.sim_twin import RATE_HZ, SimTwin

COMMAND_TOPIC = "/vehicle/command"
STATE_TOPIC = "/vehicle/state"
CHILD_FRAME_ID = "base_link"
GEAR_DRIVE = 4  # same value as VehicleCommand GEAR_DRIVE


def truth_odom_msg(stamp_ns: int, state: BicycleState, yaw_rate: float) -> Odometry:
    msg = _build_odom_msg(PoseEstimate(stamp_ns, state.x, state.y, state.yaw, state.v), FRAME_ID, CHILD_FRAME_ID)
    msg.twist.twist.angular.z = float(yaw_rate)
    return msg


def state_msg(stamp_ns: int, twin: SimTwin) -> VehicleState:
    msg = VehicleState()
    _assign_stamp(msg.header, stamp_ns)
    msg.header.frame_id = CHILD_FRAME_ID
    msg.v_mps = float(twin.state.v)
    msg.yaw_rate_rps = float(twin.yaw_rate)
    msg.steering_tire_angle_rad = float(twin.steer_rad)
    msg.accel_mps2 = float(twin.step_accel)
    msg.gear = GEAR_DRIVE
    msg.estop_latched = False
    msg.rc_override = False
    msg.mcu_ok = True
    msg.collision = False
    return msg


class SimTwinNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_twin_node")
        self.declare_parameter("rate_hz", RATE_HZ)
        self.declare_parameter("start_x_m", 0.0)
        self.declare_parameter("start_y_m", 0.0)
        self.declare_parameter("start_yaw_rad", 0.0)
        self.declare_parameter("start_v_mps", 0.0)
        # The model default (-3.0) clips the gate's emergency brake (-6.0).
        self.declare_parameter("a_min_mps2", BicycleParams().a_min)
        self.declare_parameter("imu_truth_topic", "")

        def f(name: str) -> float:
            return float(self.get_parameter(name).value)

        self._twin = SimTwin(
            BicycleState(f("start_x_m"), f("start_y_m"), f("start_yaw_rad"), f("start_v_mps")),
            BicycleParams(a_min=f("a_min_mps2")),
            rate_hz=f("rate_hz"),
        )
        self._warned_bad_command = False
        self._pub = self.create_publisher(Odometry, WHEEL_ODOM_TOPIC, 10)
        self._state_pub = self.create_publisher(VehicleState, STATE_TOPIC, 10)
        imu_truth_topic = str(self.get_parameter("imu_truth_topic").value)
        self._imu_truth_pub = self.create_publisher(Imu, imu_truth_topic, 10) if imu_truth_topic else None
        self.create_subscription(VehicleCommand, COMMAND_TOPIC, self._on_command, 10)
        self.create_timer(1.0 / f("rate_hz"), self._tick)
        self._jump_handler = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1), on_clock_change=False),
            post_callback=lambda _jump: self._twin.reset(),
        )

    def _on_command(self, msg: VehicleCommand) -> None:
        ok = self._twin.set_command(float(msg.steering_tire_angle_rad), float(msg.accel_mps2))
        if not ok and not self._warned_bad_command:
            self._warned_bad_command = True
            self.get_logger().warning("non-finite vehicle command ignored, the last good one stays")

    def _tick(self) -> None:
        twin = self._twin
        if not twin.advance_to(self.get_clock().now().nanoseconds):
            return
        self._pub.publish(truth_odom_msg(twin.stamp_ns, twin.state, twin.yaw_rate))
        self._state_pub.publish(state_msg(twin.stamp_ns, twin))
        if self._imu_truth_pub is not None:
            motion = ImuSample(twin.stamp_ns, twin.step_yaw_rate, twin.step_accel)
            self._imu_truth_pub.publish(imu_msg(motion, CHILD_FRAME_ID))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SimTwinNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
