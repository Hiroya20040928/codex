#!/usr/bin/env python3

import argparse
import sys
from typing import Optional

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from tf2_ros import Buffer, TransformException, TransformListener


class TFWaiter(Node):
    def __init__(self, from_frame: str, to_frame: str, timeout: float) -> None:
        super().__init__('wait_for_tf')
        self.from_frame = from_frame
        self.to_frame = to_frame
        self.timeout = Duration(seconds=float(timeout))
        self.buffer = Buffer(cache_time=Duration(seconds=30.0))
        self.listener = TransformListener(self.buffer, self, spin_thread=True)

    def wait(self) -> bool:
        self.get_logger().info(
            f'Waiting for transform {self.from_frame} -> {self.to_frame} (timeout {self.timeout.nanoseconds / 1e9:.1f}s)'
        )
        start_time = self.get_clock().now()
        period = 0.5
        while rclpy.ok():
            if self.buffer.can_transform(
                self.from_frame,
                self.to_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.1),
            ):
                self.get_logger().info('Transform available, continuing launch.')
                return True
            if self.get_clock().now() - start_time > self.timeout:
                self.get_logger().error('Timeout waiting for transform.')
                return False
            rclpy.spin_once(self, timeout_sec=period)
        return False


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Wait for a TF to become available.')
    parser.add_argument('--from-frame', required=True)
    parser.add_argument('--to-frame', required=True)
    parser.add_argument('--timeout', type=float, default=60.0)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = TFWaiter(args.from_frame, args.to_frame, args.timeout)
    try:
        success = node.wait()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
