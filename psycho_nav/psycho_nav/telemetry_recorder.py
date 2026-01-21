from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import List, Tuple

import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.node import Node


class TelemetryRecorder(Node):
    def __init__(self) -> None:
        super().__init__('mpc_telemetry_recorder')
        log_dir = self.declare_parameter('log_dir', 'log/telemetry').value
        sample_rate = self.declare_parameter('sample_rate', 2.0).value
        self.odom_topic = self.declare_parameter('odom_topic', '/odom').value
        self.cmd_topic = self.declare_parameter('cmd_topic', '/cmd_vel_mux').value
        self.plan_topic = self.declare_parameter('plan_topic', 'psycho_nav/biased_path').value
        self.model_states_topic = self.declare_parameter('model_states_topic', '/gazebo/model_states').value
        self.fallback_model_states_topic = self.declare_parameter('fallback_model_states_topic', '/model_states').value
        self.pedestrian_prefix = self.declare_parameter('pedestrian_prefix', 'pedestrian').value
        self.console_rate = float(self.declare_parameter('console_rate', 1.0).value)

        self._pose = None
        self._twist = None
        self._cmd = None
        self._goal = None
        self._pedestrians: List[Tuple[float, float]] = []
        self._last_console = 0.0

        self.odom_sub = self.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)
        self.cmd_sub = self.create_subscription(Twist, self.cmd_topic, self._cmd_cb, 10)
        self.plan_sub = self.create_subscription(NavPath, self.plan_topic, self._plan_cb, 10)
        self.model_sub = self.create_subscription(ModelStates, self.model_states_topic, self._model_cb, 10)
        self.model_sub_fallback = None
        if self.fallback_model_states_topic and self.fallback_model_states_topic != self.model_states_topic:
            self.model_sub_fallback = self.create_subscription(
                ModelStates, self.fallback_model_states_topic, self._model_cb, 10
            )

        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        timestamp = int(self.get_clock().now().nanoseconds * 1e-9)
        self._csv_path = log_path / f'mpc_telemetry_{timestamp}.csv'
        self._csv_file = self._csv_path.open('w', newline='', encoding='utf-8')
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow([
            'time',
            'x',
            'y',
            'yaw',
            'vx',
            'wz',
            'cmd_v',
            'cmd_w',
            'goal_x',
            'goal_y',
            'ped_count',
            'min_ped_distance',
        ])
        self._csv_file.flush()
        self.get_logger().info(f'Recording telemetry to {self._csv_path}')

        period = 1.0 / max(sample_rate, 1e-3)
        self.timer = self.create_timer(period, self._tick)

    def _odom_cb(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        yaw = _yaw_from_quat(ori.x, ori.y, ori.z, ori.w)
        self._pose = (pos.x, pos.y, yaw)
        self._twist = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _cmd_cb(self, msg: Twist) -> None:
        self._cmd = (msg.linear.x, msg.angular.z)

    def _plan_cb(self, msg: NavPath) -> None:
        if not msg.poses:
            return
        goal = msg.poses[-1].pose.position
        self._goal = (goal.x, goal.y)

    def _model_cb(self, msg: ModelStates) -> None:
        positions = []
        for name, pose in zip(msg.name, msg.pose):
            if not str(name).startswith(self.pedestrian_prefix):
                continue
            positions.append((pose.position.x, pose.position.y))
        self._pedestrians = positions

    def _tick(self) -> None:
        if self._pose is None or self._twist is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        cmd_v, cmd_w = self._cmd if self._cmd is not None else (0.0, 0.0)
        goal_x, goal_y = self._goal if self._goal is not None else (float('nan'), float('nan'))
        min_dist = self._min_ped_distance(self._pose[0], self._pose[1])
        self._writer.writerow([
            f'{now:.3f}',
            f'{self._pose[0]:.3f}',
            f'{self._pose[1]:.3f}',
            f'{self._pose[2]:.3f}',
            f'{self._twist[0]:.3f}',
            f'{self._twist[1]:.3f}',
            f'{cmd_v:.3f}',
            f'{cmd_w:.3f}',
            f'{goal_x:.3f}',
            f'{goal_y:.3f}',
            f'{len(self._pedestrians)}',
            f'{min_dist:.3f}',
        ])
        self._csv_file.flush()
        if self.console_rate > 0.0 and now - self._last_console >= self.console_rate:
            self._last_console = now
            self.get_logger().info(
                f'pose=({self._pose[0]:.2f},{self._pose[1]:.2f},{self._pose[2]:.2f}) '
                f'cmd=({cmd_v:.2f},{cmd_w:.2f}) ped={len(self._pedestrians)} '
                f'min_dist={min_dist:.2f}'
            )

    def _min_ped_distance(self, x: float, y: float) -> float:
        if not self._pedestrians:
            return float('inf')
        return min(math.hypot(x - px, y - py) for px, py in self._pedestrians)

    def destroy_node(self) -> bool:
        if hasattr(self, '_csv_file') and not self._csv_file.closed:
            self._csv_file.close()
        return super().destroy_node()


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def main() -> None:
    rclpy.init()
    node = TelemetryRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
