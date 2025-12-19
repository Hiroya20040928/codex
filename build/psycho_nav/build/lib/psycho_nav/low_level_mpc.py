"""Short-horizon MPC anchored to Nav2 and Agilex LIMO constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from rclpy.node import Node


@dataclass
class MPCParams:
    horizon: int
    dt: float
    max_speed: float
    max_yaw_rate: float
    wheelbase: float


class ShortHorizonMPC(Node):
    def __init__(self) -> None:
        super().__init__('short_horizon_mpc')
        self.params = MPCParams(
            horizon=self.declare_parameter('horizon', 10).value,
            dt=self.declare_parameter('dt', 0.2).value,
            max_speed=self.declare_parameter('max_speed', 1.0).value,
            max_yaw_rate=self.declare_parameter('max_yaw_rate', 1.0).value,
            wheelbase=self.declare_parameter('wheelbase', 0.256).value,
        )

        self.command_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.plan_sub = self.create_subscription(Path, 'psycho_nav/biased_path', self._plan_cb, 10)
        self.timer = self.create_timer(self.params.dt, self._tick)
        self.current_plan: List[PoseStamped] = []
        self.last_cmd = Twist()

    def _plan_cb(self, msg: Path) -> None:
        self.current_plan = msg.poses

    def _tick(self) -> None:
        if not self.current_plan:
            return
        x_ref, u_ref = self._rollout(self.current_plan)
        cmd = Twist()
        cmd.linear.x = float(np.clip(u_ref[0], -self.params.max_speed, self.params.max_speed))
        cmd.angular.z = float(np.clip(u_ref[1], -self.params.max_yaw_rate, self.params.max_yaw_rate))
        self.command_pub.publish(cmd)
        self.last_cmd = cmd

    def _rollout(self, poses: List[PoseStamped]) -> Tuple[np.ndarray, np.ndarray]:
        horizon = min(self.params.horizon, len(poses))
        x_ref = np.zeros((horizon, 3))
        u_ref = np.zeros((2,))
        for idx in range(horizon):
            pose = poses[idx].pose
            x_ref[idx, 0] = pose.position.x
            x_ref[idx, 1] = pose.position.y
        if horizon >= 2:
            dx = x_ref[1, 0] - x_ref[0, 0]
            dy = x_ref[1, 1] - x_ref[0, 1]
            distance = np.hypot(dx, dy)
            heading = np.arctan2(dy, dx)
            u_ref[0] = min(distance / self.params.dt, self.params.max_speed)
            u_ref[1] = heading / self.params.dt
        return x_ref, u_ref


def main() -> None:
    rclpy.init()
    node = ShortHorizonMPC()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
