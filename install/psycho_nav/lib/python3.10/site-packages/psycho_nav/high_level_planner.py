"""Long-horizon planner that biases Nav2 goals with psychological costs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node

from .psychology_model import PersonaLoader, PsychologicalStateModel


@dataclass
class Waypoint:
    x: float
    y: float
    theta: float


class LongHorizonPlanner(Node):
    def __init__(self) -> None:
        super().__init__('long_horizon_planner')
        persona_file = self.declare_parameter('persona_file', 'config/persona.yaml').value
        persona_name = self.declare_parameter('persona', 'default').value
        self.persona = PersonaLoader(persona_file).get(persona_name)
        self.psych_model = PsychologicalStateModel(self.persona)

        self.raw_path_sub = self.create_subscription(Path, 'nav2_plan', self._path_cb, 10)
        self.goal_pub = self.create_publisher(PoseStamped, 'psycho_nav/goal', 10)
        self.debug_pub = self.create_publisher(Path, 'psycho_nav/biased_path', 10)

        self.window = self.declare_parameter('window', 8).value
        self.bias_gain = self.declare_parameter('bias_gain', 2.0).value

    def _path_cb(self, msg: Path) -> None:
        if not msg.poses:
            return
        rel_people = self._synthesize_perceived_people()
        psy_state = self.psych_model.evaluate(rel_people)

        biased_path = self._bias_path(msg.poses, psy_state)
        self._publish_goal(biased_path[-1])
        self.debug_pub.publish(Path(header=msg.header, poses=biased_path))

    def _synthesize_perceived_people(self) -> List[tuple]:
        # In real deployment this would come from perception or digital twin.
        horizon = np.linspace(0.5, 4.0, num=self.window)
        people = []
        for d in horizon:
            lateral = 0.4 * math.sin(d)
            people.append((d, lateral))
        return people

    def _bias_path(self, poses: List[PoseStamped], psy_state) -> List[PoseStamped]:
        biased = []
        for idx, pose in enumerate(poses[: self.window]):
            weight = 1.0 + self.bias_gain * psy_state.proxemic_cost
            offset = weight * 0.1
            pose.pose.position.y += offset
            biased.append(pose)
        biased.extend(poses[self.window :])
        return biased

    def _publish_goal(self, pose: PoseStamped) -> None:
        pose.header.stamp = self.get_clock().now().to_msg()
        self.goal_pub.publish(pose)


def main() -> None:
    rclpy.init()
    node = LongHorizonPlanner()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
