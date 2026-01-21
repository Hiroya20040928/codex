import argparse
import csv
import math
import sys
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
import yaml


def _yaw_to_quat(yaw):
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def _load_goals(path: Path):
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    goals = []
    for entry in data.get('goals', []):
        goals.append({
            'x': float(entry.get('x', 0.0)),
            'y': float(entry.get('y', 0.0)),
            'yaw': float(entry.get('yaw', 0.0)),
        })
    return goals


def main():
    parser = argparse.ArgumentParser(description="NavigateToPose goal sweep test.")
    parser.add_argument('--frame', default='map')
    parser.add_argument('--goal-file', default='')
    parser.add_argument('--timeout', type=float, default=120.0)
    parser.add_argument('--output', default='log/goal_sweep.csv')
    parser.add_argument('--x', type=float, action='append', default=[])
    parser.add_argument('--y', type=float, action='append', default=[])
    parser.add_argument('--yaw', type=float, action='append', default=[])
    args = parser.parse_args()

    goals = []
    if args.goal_file:
        goals = _load_goals(Path(args.goal_file))
    if args.x and args.y:
        for idx, x in enumerate(args.x):
            y = args.y[idx] if idx < len(args.y) else args.y[-1]
            yaw = args.yaw[idx] if idx < len(args.yaw) else 0.0
            goals.append({'x': float(x), 'y': float(y), 'yaw': float(yaw)})
    if not goals:
        goals = [
            {'x': 1.0, 'y': 0.0, 'yaw': 0.0},
            {'x': 0.0, 'y': 1.0, 'yaw': 1.57},
            {'x': -1.0, 'y': 0.0, 'yaw': 3.14},
        ]

    rclpy.init()
    node = rclpy.create_node('nav2_goal_sweep_test')
    try:
        action_client = ActionClient(node, NavigateToPose, '/navigate_to_pose')
        if not action_client.wait_for_server(timeout_sec=10.0):
            node.get_logger().error('NavigateToPose action server not available')
            return 1

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['goal_x', 'goal_y', 'goal_yaw', 'result', 'elapsed_sec'])

            for goal in goals:
                pose = PoseStamped()
                pose.header.frame_id = args.frame
                pose.header.stamp = node.get_clock().now().to_msg()
                pose.pose.position.x = goal['x']
                pose.pose.position.y = goal['y']
                qx, qy, qz, qw = _yaw_to_quat(goal['yaw'])
                pose.pose.orientation.x = qx
                pose.pose.orientation.y = qy
                pose.pose.orientation.z = qz
                pose.pose.orientation.w = qw

                goal_msg = NavigateToPose.Goal()
                goal_msg.pose = pose

                start = time.time()
                send_future = action_client.send_goal_async(goal_msg)
                rclpy.spin_until_future_complete(node, send_future, timeout_sec=10.0)
                goal_handle = send_future.result()
                if goal_handle is None or not goal_handle.accepted:
                    node.get_logger().error('Goal rejected')
                    writer.writerow([goal['x'], goal['y'], goal['yaw'], 'rejected', 0.0])
                    csvfile.flush()
                    continue

                result_future = goal_handle.get_result_async()
                rclpy.spin_until_future_complete(node, result_future, timeout_sec=args.timeout)
                elapsed = time.time() - start
                if result_future.result() is None:
                    node.get_logger().error('Goal timeout')
                    writer.writerow([goal['x'], goal['y'], goal['yaw'], 'timeout', f'{elapsed:.2f}'])
                    csvfile.flush()
                    continue

                status = result_future.result().status
                result_label = 'unknown'
                if status == 4:
                    result_label = 'succeeded'
                elif status == 5:
                    result_label = 'canceled'
                elif status == 6:
                    result_label = 'aborted'
                node.get_logger().info(f'Goal result: {result_label} ({elapsed:.1f}s)')
                writer.writerow([goal['x'], goal['y'], goal['yaw'], result_label, f'{elapsed:.2f}'])
                csvfile.flush()

        node.get_logger().info(f'Results written to {output_path}')
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
