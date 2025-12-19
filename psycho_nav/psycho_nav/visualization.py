"""Publishes the MPC trajectory as a red line strip for RViz."""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Path
from rclpy.node import Node
from visualization_msgs.msg import Marker


class MPCVisualizer(Node):
    def __init__(self) -> None:
        super().__init__('mpc_visualizer')
        self.marker_pub = self.create_publisher(Marker, 'psycho_nav/trajectory_marker', 1)
        self.plan_sub = self.create_subscription(Path, 'psycho_nav/biased_path', self._path_cb, 10)

    def _path_cb(self, msg: Path) -> None:
        marker = Marker()
        marker.header = msg.header
        marker.ns = 'mpc'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.05
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 0.9
        marker.pose.orientation.w = 1.0
        marker.points = [Point(x=p.pose.position.x, y=p.pose.position.y, z=0.05) for p in msg.poses]
        self.marker_pub.publish(marker)


def main() -> None:
    rclpy.init()
    node = MPCVisualizer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
