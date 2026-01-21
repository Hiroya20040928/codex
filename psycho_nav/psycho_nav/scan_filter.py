from __future__ import annotations

import math
from typing import List

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class ScanFilter(Node):
    def __init__(self) -> None:
        super().__init__('scan_filter')
        self.input_topic = self.declare_parameter('input_topic', '/scan').value
        self.output_topic = self.declare_parameter('output_topic', '/scan_filtered').value
        self.min_range = float(self.declare_parameter('min_range', 0.35).value)
        self.max_range = float(self.declare_parameter('max_range', 8.0).value)
        self.keep_inf = bool(self.declare_parameter('keep_inf', True).value)
        self.frame_id = self.declare_parameter('frame_id', '').value
        self.log_interval = float(self.declare_parameter('log_interval', 2.0).value)
        self._last_log_time = self.get_clock().now()

        self.pub = self.create_publisher(LaserScan, self.output_topic, 10)
        self.sub = self.create_subscription(LaserScan, self.input_topic, self._scan_cb, 10)

        self.get_logger().info(
            f'ScanFilter: {self.input_topic} -> {self.output_topic} '
            f'(min={self.min_range:.2f}, max={self.max_range:.2f})'
        )

    def _scan_cb(self, msg: LaserScan) -> None:
        ranges = list(msg.ranges)
        filtered = 0
        for idx, value in enumerate(ranges):
            if not math.isfinite(value):
                if not self.keep_inf:
                    ranges[idx] = self.max_range
                    filtered += 1
                continue
            if value < self.min_range or value > self.max_range:
                ranges[idx] = float('inf') if self.keep_inf else self.max_range
                filtered += 1

        out = LaserScan()
        out.header = msg.header
        if self.frame_id:
            out.header.frame_id = self.frame_id
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = self.min_range
        out.range_max = self.max_range
        out.ranges = ranges
        out.intensities = list(msg.intensities) if msg.intensities else []
        self.pub.publish(out)

        if self.log_interval > 0.0:
            now = self.get_clock().now()
            if (now - self._last_log_time).nanoseconds >= int(self.log_interval * 1e9):
                self._last_log_time = now
                total = len(ranges)
                self.get_logger().info(f'Filtered {filtered}/{total} ranges')


def main() -> None:
    rclpy.init()
    node = ScanFilter()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
