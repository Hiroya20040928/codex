"""Long-horizon planner that biases Nav2 goals with psychological costs."""

from __future__ import annotations

import math
import copy
from dataclasses import dataclass
from typing import List

import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node

from .psychology_model import (
    EnvironmentLoader,
    PedestrianObservation,
    PersonaLoader,
    PsychologicalEnvironment,
    PsychologicalStateModel,
)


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
        self.robot_model_name = self.declare_parameter('robot_model_name', 'psycho_limo').value
        self.pedestrian_prefix = self.declare_parameter('pedestrian_prefix', 'pedestrian').value
        follower_pose_topic = self.declare_parameter('follower_pose_topic', '').value
        model_states_topic = self.declare_parameter(
            'model_states_topic', '/gazebo/model_states'
        ).value
        fallback_model_states_topic = self.declare_parameter(
            'fallback_model_states_topic', '/model_states'
        ).value
        env_file = self.declare_parameter('psychology_env_file', '').value
        env = PsychologicalEnvironment()
        if env_file:
            env = EnvironmentLoader(env_file).get()
        self.persona = PersonaLoader(persona_file).get(persona_name)
        self.psych_model = PsychologicalStateModel(self.persona, env)

        self._pedestrians = []
        plan_topic = self.declare_parameter('plan_topic', '/plan').value
        self.raw_path_sub = self.create_subscription(Path, plan_topic, self._path_cb, 10)
        self.model_states_sub = self.create_subscription(
            ModelStates, model_states_topic, self._model_states_cb, 10
        )
        self.model_states_sub_fallback = None
        if fallback_model_states_topic and fallback_model_states_topic != model_states_topic:
            self.model_states_sub_fallback = self.create_subscription(
                ModelStates, fallback_model_states_topic, self._model_states_cb, 10
            )
        self.goal_pub = self.create_publisher(PoseStamped, 'psycho_nav/goal', 10)
        self.debug_pub = self.create_publisher(Path, 'psycho_nav/biased_path', 10)
        self._follower_pose: PoseStamped | None = None
        self._follower_sub = None
        if follower_pose_topic:
            self._follower_sub = self.create_subscription(
                PoseStamped, follower_pose_topic, self._follower_cb, 10
            )

        self.window = self.declare_parameter('window', 8).value
        self.bias_gain = self.declare_parameter('bias_gain', 2.0).value
        self.max_offset = self.declare_parameter('max_offset', 0.6).value
        self.pedestrian_max_range = self.declare_parameter('pedestrian_max_range', 6.0).value
        self.goal_bias_disable_radius = self.declare_parameter('goal_bias_disable_radius', 1.0).value

    def _path_cb(self, msg: Path) -> None:
        if not msg.poses:
            return
        biased_path = self._bias_path(msg.poses)
        self._publish_goal(biased_path[-1])
        self.debug_pub.publish(Path(header=msg.header, poses=biased_path))

    def _model_states_cb(self, msg: ModelStates) -> None:
        if not msg.name:
            return

        ped_states = []
        for name, pose, twist in zip(msg.name, msg.pose, msg.twist):
            if not name.startswith(self.pedestrian_prefix):
                continue
            group_id = self._parse_group_id(name)
            ped_states.append({
                'x': pose.position.x,
                'y': pose.position.y,
                'vx': twist.linear.x,
                'vy': twist.linear.y,
                'group_id': group_id,
            })

        self._pedestrians = ped_states

    def _follower_cb(self, msg: PoseStamped) -> None:
        self._follower_pose = msg

    def _parse_group_id(self, name: str) -> int:
        if '_g' not in name:
            return -1
        tail = name.split('_g', 1)[1]
        digits = ''.join(ch for ch in tail if ch.isdigit())
        return int(digits) if digits else -1

    def _heading_for_index(self, poses: List[PoseStamped], idx: int) -> float:
        if idx + 1 < len(poses):
            dx = poses[idx + 1].pose.position.x - poses[idx].pose.position.x
            dy = poses[idx + 1].pose.position.y - poses[idx].pose.position.y
        elif idx > 0:
            dx = poses[idx].pose.position.x - poses[idx - 1].pose.position.x
            dy = poses[idx].pose.position.y - poses[idx - 1].pose.position.y
        else:
            dx = 1.0
            dy = 0.0
        return math.atan2(dy, dx)

    def _bias_path(self, poses: List[PoseStamped]) -> List[PoseStamped]:
        biased = []
        goal = poses[-1].pose.position
        for idx, pose in enumerate(poses):
            new_pose = copy.deepcopy(pose)
            dist_to_goal = math.hypot(
                pose.pose.position.x - goal.x,
                pose.pose.position.y - goal.y,
            )
            if dist_to_goal <= float(self.goal_bias_disable_radius):
                biased.append(new_pose)
                continue
            if idx < self.window and self._pedestrians:
                heading = self._heading_for_index(poses, idx)
                observations = []
                for ped in self._pedestrians:
                    dx = ped['x'] - pose.pose.position.x
                    dy = ped['y'] - pose.pose.position.y
                    if math.hypot(dx, dy) > self.pedestrian_max_range:
                        continue
                    observations.append(
                        PedestrianObservation(
                            x=ped['x'],
                            y=ped['y'],
                            vx=ped['vx'],
                            vy=ped['vy'],
                            group_id=ped['group_id'],
                        )
                    )

                follower_pos = None
                if self._follower_pose is not None:
                    follower_pos = (
                        self._follower_pose.pose.position.x,
                        self._follower_pose.pose.position.y,
                    )
                bias_x, bias_y = self.psych_model.compute_bias_vector(
                    (pose.pose.position.x, pose.pose.position.y),
                    heading,
                    observations,
                    follower_pos,
                )
                bias_x *= self.bias_gain
                bias_y *= self.bias_gain

                mag = math.hypot(bias_x, bias_y)
                if mag > self.max_offset > 1e-3:
                    scale = self.max_offset / mag
                    bias_x *= scale
                    bias_y *= scale

                new_pose.pose.position.x += bias_x
                new_pose.pose.position.y += bias_y

            biased.append(new_pose)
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
