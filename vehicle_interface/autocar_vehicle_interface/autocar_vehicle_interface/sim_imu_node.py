"""ROS 2 adapter around imu_sim.SimImu. Simulation only.

Publishes sensor_msgs/Imu on the topic loc_node subscribes to. It must never
run next to a real IMU, so vehicle.launch.py does not start it.

The true motion comes from truth_topic, a noise-free sensor_msgs/Imu that
sim_twin_node publishes when its imu_truth_topic parameter is set. The odometry
of the twin cannot serve: it has no acceleration field, and its yaw rate is the
one at the end of the step, while the filter integrates the mean over the step.

One sample goes out per truth message, with the same stamp, so the samples stop
when the twin stops. The publisher is reliable because loc_node subscribes
reliably, and a best effort publisher would not match it.

Only angular_velocity.z and linear_acceleration.x are simulated. The other axes
carry COV_UNUSED as variance, also lateral acceleration, which is not zero in a
turn. linear_acceleration.z is gravity, as a level IMU reads it. There is no
orientation, which the message marks with -1 in its covariance. The covariances
hold the white noise; the gyro bias is not in them.
"""
from __future__ import annotations

import math

import rclpy
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu

from autocar_loc.ekf import GYRO_BIAS_TRUE, SIGMA_ACCEL, SIGMA_GYRO
from autocar_loc.loc_node import IMU_TOPIC, _assign_stamp
from autocar_loc.pose import COV_UNUSED
from autocar_vehicle_interface.imu_sim import ImuSample, SimImu

TRUTH_TOPIC = "/sim/imu_truth"
FRAME_ID = "imu_link"
GRAVITY_MPS2 = 9.81


def imu_msg(sample: ImuSample, frame_id: str, var_gyro: float = 0.0, var_accel: float = 0.0) -> Imu:
    msg = Imu()
    _assign_stamp(msg.header, sample.stamp_ns)
    msg.header.frame_id = frame_id
    msg.orientation.x = msg.orientation.y = msg.orientation.z = 0.0
    msg.orientation.w = 1.0
    msg.orientation_covariance = [-1.0] + [0.0] * 8
    msg.angular_velocity.x = msg.angular_velocity.y = 0.0
    msg.angular_velocity.z = float(sample.gyro_z)
    msg.angular_velocity_covariance = [COV_UNUSED, 0.0, 0.0, 0.0, COV_UNUSED, 0.0, 0.0, 0.0, float(var_gyro)]
    msg.linear_acceleration.x = float(sample.accel_x)
    msg.linear_acceleration.y = 0.0
    msg.linear_acceleration.z = GRAVITY_MPS2
    msg.linear_acceleration_covariance = [float(var_accel), 0.0, 0.0, 0.0, COV_UNUSED, 0.0, 0.0, 0.0, COV_UNUSED]
    return msg


class SimImuNode(Node):
    def __init__(self) -> None:
        super().__init__("sim_imu_node")
        self.declare_parameter("truth_topic", TRUTH_TOPIC)
        self.declare_parameter("frame_id", FRAME_ID)
        self.declare_parameter("seed", 0)
        self.declare_parameter("sigma_gyro_radps", SIGMA_GYRO)
        self.declare_parameter("gyro_bias_radps", GYRO_BIAS_TRUE)
        self.declare_parameter("sigma_accel_mps2", SIGMA_ACCEL)

        def f(name: str) -> float:
            return float(self.get_parameter(name).value)

        self._frame_id = str(self.get_parameter("frame_id").value)
        self._imu = SimImu(
            seed=int(self.get_parameter("seed").value),
            sigma_gyro=f("sigma_gyro_radps"),
            gyro_bias=f("gyro_bias_radps"),
            sigma_accel=f("sigma_accel_mps2"),
        )
        self._pub = self.create_publisher(Imu, IMU_TOPIC, 10)
        self.create_subscription(Imu, str(self.get_parameter("truth_topic").value), self._on_truth, 10)
        self._jump_handler = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1), on_clock_change=False),
            post_callback=lambda _jump: self._imu.reset(),
        )

    def _on_truth(self, msg: Imu) -> None:
        yaw_rate, accel = float(msg.angular_velocity.z), float(msg.linear_acceleration.x)
        if not (math.isfinite(yaw_rate) and math.isfinite(accel)):
            return
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        sample = self._imu.step(stamp_ns, yaw_rate, accel)
        self._pub.publish(imu_msg(sample, self._frame_id, self._imu.sigma_gyro**2, self._imu.sigma_accel**2))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SimImuNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
