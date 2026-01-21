from __future__ import annotations

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class CmdVelMux(Node):
    def __init__(self) -> None:
        super().__init__('cmd_vel_mux')
        self.nav2_topic = self.declare_parameter('nav2_cmd_vel_topic', '/cmd_vel').value
        self.mpc_topic = self.declare_parameter('mpc_cmd_vel_topic', '/cmd_vel_mpc').value
        self.output_topic = self.declare_parameter('output_cmd_vel_topic', '/cmd_vel_mux').value
        self.mode = self.declare_parameter('mode', 'auto').value
        self.auto_timeout = self.declare_parameter('auto_timeout', 0.5).value
        self.publish_rate = self.declare_parameter('publish_rate', 20.0).value

        self._nav2_msg: Twist | None = None
        self._mpc_msg: Twist | None = None
        self._nav2_stamp = 0.0
        self._mpc_stamp = 0.0

        self.nav2_sub = self.create_subscription(Twist, self.nav2_topic, self._nav2_cb, 10)
        self.mpc_sub = self.create_subscription(Twist, self.mpc_topic, self._mpc_cb, 10)
        self.publisher = self.create_publisher(Twist, self.output_topic, 10)
        self.timer = self.create_timer(1.0 / max(self.publish_rate, 1e-3), self._tick)

    def _nav2_cb(self, msg: Twist) -> None:
        self._nav2_msg = msg
        self._nav2_stamp = self.get_clock().now().nanoseconds * 1e-9

    def _mpc_cb(self, msg: Twist) -> None:
        self._mpc_msg = msg
        self._mpc_stamp = self.get_clock().now().nanoseconds * 1e-9

    def _select_msg(self) -> Twist | None:
        mode = str(self.mode).lower()
        if mode == 'nav2':
            return self._nav2_msg
        if mode == 'mpc':
            return self._mpc_msg
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._mpc_msg is not None and (now - self._mpc_stamp) <= float(self.auto_timeout):
            return self._mpc_msg
        return self._nav2_msg

    def _tick(self) -> None:
        msg = self._select_msg()
        if msg is None:
            return
        self.publisher.publish(msg)


def main() -> None:
    rclpy.init()
    node = CmdVelMux()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
