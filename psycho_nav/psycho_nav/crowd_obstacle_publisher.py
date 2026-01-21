from __future__ import annotations

import math
from typing import List, Tuple

import rclpy
from gazebo_msgs.msg import ModelStates
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


class CrowdObstaclePublisher(Node):
    def __init__(self) -> None:
        super().__init__('crowd_obstacle_publisher')
        self.model_states_topic = self.declare_parameter(
            'model_states_topic', '/gazebo/model_states'
        ).value
        self.fallback_model_states_topic = self.declare_parameter(
            'fallback_model_states_topic', '/model_states'
        ).value
        self.pedestrian_prefix = self.declare_parameter('pedestrian_prefix', 'pedestrian').value
        self.robot_model_name = self.declare_parameter('robot_model_name', 'psycho_limo').value
        self.frame_id = self.declare_parameter('frame_id', 'base_link').value
        self.point_z = self.declare_parameter('point_z', 0.0).value
        self.inflate_radius = self.declare_parameter('inflate_radius', 0.6).value
        self.ring_points = self.declare_parameter('ring_points', 8).value
        self.publish_rate = self.declare_parameter('publish_rate', 5.0).value
        self.publish_empty = self.declare_parameter('publish_empty', True).value
        self.dynamic_speed_threshold = self.declare_parameter('dynamic_speed_threshold', 0.15).value
        self.prediction_horizon = self.declare_parameter('prediction_horizon', 1.2).value
        self.prediction_steps = self.declare_parameter('prediction_steps', 3).value
        self.publish_static = self.declare_parameter('publish_static', True).value
        self.publish_predicted = self.declare_parameter('publish_predicted', True).value
        self.use_relative_velocity = self.declare_parameter('use_relative_velocity', True).value
        self.odom_topic = self.declare_parameter('odom_topic', '/odom').value

        self._positions: List[Tuple[float, float, float, float]] = []
        self._robot_velocity = (0.0, 0.0)
        self._robot_pose = None
        self._model_sub = self.create_subscription(
            ModelStates, self.model_states_topic, self._model_states_cb, 10
        )
        self._fallback_sub = None
        if self.fallback_model_states_topic and self.fallback_model_states_topic != self.model_states_topic:
            self._fallback_sub = self.create_subscription(
                ModelStates, self.fallback_model_states_topic, self._model_states_cb, 10
            )

        self._odom_sub = self.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)
        self.publisher = self.create_publisher(PointCloud2, '/crowd/obstacles', 10)
        self.timer = self.create_timer(1.0 / max(self.publish_rate, 1e-3), self._publish_cloud)

    def _odom_cb(self, msg: Odometry) -> None:
        yaw = _yaw_from_quat(
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        )
        self._robot_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        vx_body = msg.twist.twist.linear.x
        vy_body = msg.twist.twist.linear.y
        vx_world = math.cos(yaw) * vx_body - math.sin(yaw) * vy_body
        vy_world = math.sin(yaw) * vx_body + math.cos(yaw) * vy_body
        self._robot_velocity = (vx_world, vy_world)

    def _model_states_cb(self, msg: ModelStates) -> None:
        positions = []
        for name, pose, twist in zip(msg.name, msg.pose, msg.twist):
            if name == self.robot_model_name:
                continue
            if not name.startswith(self.pedestrian_prefix):
                continue
            positions.append((pose.position.x, pose.position.y, twist.linear.x, twist.linear.y))
        self._positions = positions

    def _publish_cloud(self) -> None:
        points: List[Tuple[float, float, float]] = []
        radius = float(self.inflate_radius)
        ring_points = max(int(self.ring_points), 0)
        use_base_link = str(self.frame_id) == 'base_link'
        if use_base_link and self._robot_pose is None:
            if self.publish_empty:
                self._publish_points(points)
            return
        cos_yaw = sin_yaw = 0.0
        robot_x = robot_y = 0.0
        if use_base_link and self._robot_pose is not None:
            robot_x, robot_y, robot_yaw = self._robot_pose
            cos_yaw = math.cos(-robot_yaw)
            sin_yaw = math.sin(-robot_yaw)
        for x, y, vx, vy in self._positions:
            rel_vx, rel_vy = vx, vy
            if self.use_relative_velocity:
                rel_vx -= self._robot_velocity[0]
                rel_vy -= self._robot_velocity[1]
            speed = math.hypot(rel_vx, rel_vy)
            is_dynamic = speed >= float(self.dynamic_speed_threshold)
            x_use, y_use = x, y
            rel_vx_use, rel_vy_use = rel_vx, rel_vy
            if use_base_link and self._robot_pose is not None:
                dx = x - robot_x
                dy = y - robot_y
                x_use = cos_yaw * dx - sin_yaw * dy
                y_use = sin_yaw * dx + cos_yaw * dy
                rel_vx_use = cos_yaw * rel_vx - sin_yaw * rel_vy
                rel_vy_use = sin_yaw * rel_vx + cos_yaw * rel_vy

            if self.publish_static or is_dynamic:
                self._append_ring(points, x_use, y_use, radius, ring_points)

            if self.publish_predicted and is_dynamic and self.prediction_steps > 0:
                step_dt = float(self.prediction_horizon) / float(self.prediction_steps)
                for step in range(1, int(self.prediction_steps) + 1):
                    px = x_use + rel_vx_use * step_dt * step
                    py = y_use + rel_vy_use * step_dt * step
                    self._append_ring(points, px, py, radius, ring_points)
        if not points and not self.publish_empty:
            return
        self._publish_points(points)

    def _publish_points(self, points: List[Tuple[float, float, float]]) -> None:
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = str(self.frame_id)
        cloud = point_cloud2.create_cloud_xyz32(header, points)
        self.publisher.publish(cloud)

    def _append_ring(self, points: List[Tuple[float, float, float]],
                     x: float, y: float, radius: float, ring_points: int) -> None:
        points.append((x, y, float(self.point_z)))
        if radius <= 1e-3 or ring_points <= 0:
            return
        for i in range(ring_points):
            angle = 2.0 * math.pi * i / ring_points
            points.append((x + radius * math.cos(angle), y + radius * math.sin(angle),
                           float(self.point_z)))


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def main() -> None:
    rclpy.init()
    node = CrowdObstaclePublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
