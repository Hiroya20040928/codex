import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient


def _yaw_to_quat(yaw):
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def _wait_for_active(node, timeout_s):
    client = node.create_client(GetState, "/bt_navigator/get_state")
    end_time = time.time() + timeout_s
    while time.time() < end_time:
        if not client.wait_for_service(timeout_sec=1.0):
            continue
        future = client.call_async(GetState.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
        if future.result() is None:
            continue
        state = future.result().current_state
        if state.id == 3 or state.label == "active":
            return True
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Minimal NavigateToPose goal acceptance test."
    )
    parser.add_argument("--frame", default="map")
    parser.add_argument("--x", type=float, default=0.0)
    parser.add_argument("--y", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("nav2_goal_acceptance_test")

    try:
        if not _wait_for_active(node, args.timeout):
            node.get_logger().error("bt_navigator did not become active in time")
            return 1

        action_client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
        if not action_client.wait_for_server(timeout_sec=args.timeout):
            node.get_logger().error("NavigateToPose action server not available")
            return 1

        pose = PoseStamped()
        pose.header.frame_id = args.frame
        pose.header.stamp = node.get_clock().now().to_msg()
        pose.pose.position.x = args.x
        pose.pose.position.y = args.y
        qx, qy, qz, qw = _yaw_to_quat(args.yaw)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose

        send_future = action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(node, send_future, timeout_sec=10.0)
        if send_future.result() is None:
            node.get_logger().error("No goal response from NavigateToPose")
            return 1

        goal_handle = send_future.result()
        if not goal_handle.accepted:
            node.get_logger().error("NavigateToPose goal was rejected")
            return 2

        node.get_logger().info("NavigateToPose goal accepted")
        cancel_future = goal_handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node, cancel_future, timeout_sec=2.0)
        node.get_logger().info("Goal acceptance test passed")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
