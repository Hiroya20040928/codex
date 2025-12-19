"""Bridge node that requests Nav2 plans and feeds them to the MPC."""

from __future__ import annotations

from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import Path
from rclpy.action import ActionClient
from rclpy.node import Node


class SlamNavBridge(Node):
    def __init__(self) -> None:
        super().__init__('slam_nav_bridge')
        self.goal_sub = self.create_subscription(PoseStamped, 'psycho_nav/goal', self._goal_cb, 10)
        self.plan_pub = self.create_publisher(Path, 'nav2_plan', 10)
        self.client = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.pending_goal: Optional[rclpy.task.Future] = None

    def _goal_cb(self, msg: PoseStamped) -> None:
        if not self.client.wait_for_server(timeout_sec=0.5):
            self.get_logger().warn('Nav2 action server unavailable')
            return
        goal_msg = ComputePathToPose.Goal()
        goal_msg.goal = msg
        goal_msg.start.pose = msg
        self.pending_goal = self.client.send_goal_async(goal_msg)
        self.pending_goal.add_done_callback(self._goal_done_cb)

    def _goal_done_cb(self, future) -> None:
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn('Nav2 rejected path request')
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result_cb)

    def _result_cb(self, future) -> None:
        result = future.result().result
        self.plan_pub.publish(result.path)


def main() -> None:
    rclpy.init()
    node = SlamNavBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
