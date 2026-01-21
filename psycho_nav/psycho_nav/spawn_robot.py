from __future__ import annotations

import math

import rclpy
from gazebo_msgs.srv import SpawnEntity
from geometry_msgs.msg import Pose
from rclpy.node import Node


class SpawnRobot(Node):
    def __init__(self) -> None:
        super().__init__('spawn_robot')
        self.robot_description = self.declare_parameter('robot_description', '').value
        self.robot_name = self.declare_parameter('robot_name', 'psycho_limo').value
        self.robot_namespace = self.declare_parameter('robot_namespace', '').value
        self.reference_frame = self.declare_parameter('reference_frame', '').value
        self.spawn_timeout = self.declare_parameter('spawn_timeout', 30.0).value
        self.x = self.declare_parameter('x', 0.0).value
        self.y = self.declare_parameter('y', 0.0).value
        self.z = self.declare_parameter('z', 0.05).value
        self.roll = self.declare_parameter('roll', 0.0).value
        self.pitch = self.declare_parameter('pitch', 0.0).value
        self.yaw = self.declare_parameter('yaw', 0.0).value

        self.spawn_client = self.create_client(SpawnEntity, '/spawn_entity')

    def spawn(self) -> bool:
        if not self.robot_description:
            self.get_logger().error('robot_description is empty, cannot spawn robot')
            return False
        timeout = float(self.spawn_timeout)
        if not self.spawn_client.wait_for_service(timeout_sec=timeout):
            self.get_logger().error('Timed out waiting for /spawn_entity service')
            return False

        req = SpawnEntity.Request()
        req.name = str(self.robot_name)
        req.xml = self.robot_description
        req.robot_namespace = str(self.robot_namespace)
        req.reference_frame = str(self.reference_frame)

        pose = Pose()
        pose.position.x = float(self.x)
        pose.position.y = float(self.y)
        pose.position.z = float(self.z)
        qx, qy, qz, qw = _euler_to_quaternion(float(self.roll), float(self.pitch), float(self.yaw))
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        req.initial_pose = pose

        future = self.spawn_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None:
            self.get_logger().error('Spawn service call failed')
            return False
        if not response.success:
            self.get_logger().error(f'Spawn failed: {response.status_message}')
            return False
        self.get_logger().info(f'Spawned robot: {req.name}')
        return True


def _euler_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def main() -> None:
    rclpy.init()
    node = SpawnRobot()
    try:
        node.spawn()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
