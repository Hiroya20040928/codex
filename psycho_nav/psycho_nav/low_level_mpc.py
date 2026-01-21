"""Short-horizon MPC anchored to Nav2 and Agilex LIMO constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import math
import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

from .psychology_model import EnvironmentLoader, PedestrianObservation, PersonaLoader, PsychologicalEnvironment, PsychologicalStateModel

@dataclass
class MPCParams:
    horizon: int
    dt: float
    max_speed: float
    max_yaw_rate: float
    wheelbase: float
    min_speed: float
    min_yaw_rate: float
    v_samples: int
    w_samples: int
    path_weight: float
    goal_weight: float
    control_weight: float
    smooth_weight: float
    psych_weight: float
    heading_weight: float
    speed_weight: float
    min_ped_distance: float
    max_psych_cost: float
    hard_penalty: float
    max_accel: float
    max_yaw_accel: float
    target_speed: float
    lookahead_distance: float
    goal_tolerance: float
    min_command_speed: float
    costmap_obstacle_threshold: int
    costmap_unknown_penalty: float
    costmap_outside_penalty: float
    costmap_cost_scale: float


class ShortHorizonMPC(Node):
    def __init__(self) -> None:
        super().__init__('short_horizon_mpc')
        cmd_vel_topic = self.declare_parameter('cmd_vel_topic', 'cmd_vel').value
        persona_file = self.declare_parameter('persona_file', 'config/persona.yaml').value
        persona_name = self.declare_parameter('persona', 'default').value
        env_file = self.declare_parameter('psychology_env_file', '').value
        follower_pose_topic = self.declare_parameter('follower_pose_topic', '').value
        self.params = MPCParams(
            horizon=self.declare_parameter('horizon', 10).value,
            dt=self.declare_parameter('dt', 0.2).value,
            max_speed=self.declare_parameter('max_speed', 0.8).value,
            max_yaw_rate=self.declare_parameter('max_yaw_rate', 1.5).value,
            wheelbase=self.declare_parameter('wheelbase', 0.256).value,
            min_speed=self.declare_parameter('min_speed', 0.0).value,
            min_yaw_rate=self.declare_parameter('min_yaw_rate', -1.5).value,
            v_samples=self.declare_parameter('v_samples', 5).value,
            w_samples=self.declare_parameter('w_samples', 7).value,
            path_weight=self.declare_parameter('path_weight', 1.0).value,
            goal_weight=self.declare_parameter('goal_weight', 2.0).value,
            control_weight=self.declare_parameter('control_weight', 0.1).value,
            smooth_weight=self.declare_parameter('smooth_weight', 0.2).value,
            psych_weight=self.declare_parameter('psych_weight', 0.5).value,
            heading_weight=self.declare_parameter('heading_weight', 0.4).value,
            speed_weight=self.declare_parameter('speed_weight', 0.2).value,
            min_ped_distance=self.declare_parameter('min_ped_distance', 0.6).value,
            max_psych_cost=self.declare_parameter('max_psych_cost', 5.0).value,
            hard_penalty=self.declare_parameter('hard_penalty', 1000.0).value,
            max_accel=self.declare_parameter('max_accel', 0.6).value,
            max_yaw_accel=self.declare_parameter('max_yaw_accel', 2.5).value,
            target_speed=self.declare_parameter('target_speed', 0.5).value,
            lookahead_distance=self.declare_parameter('lookahead_distance', 0.8).value,
            goal_tolerance=self.declare_parameter('goal_tolerance', 0.25).value,
            min_command_speed=self.declare_parameter('min_command_speed', 0.05).value,
            costmap_obstacle_threshold=self.declare_parameter('costmap_obstacle_threshold', 80).value,
            costmap_unknown_penalty=self.declare_parameter('costmap_unknown_penalty', 5.0).value,
            costmap_outside_penalty=self.declare_parameter('costmap_outside_penalty', 5.0).value,
            costmap_cost_scale=self.declare_parameter('costmap_cost_scale', 0.5).value,
        )

        self.command_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.debug_pub = self.create_publisher(Float32MultiArray, 'mpc/debug', 10)
        self.predicted_pub = self.create_publisher(Path, 'mpc/predicted_path', 10)
        self.plan_sub = self.create_subscription(Path, 'psycho_nav/biased_path', self._plan_cb, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.timer = self.create_timer(self.params.dt, self._tick)
        self.current_plan: List[PoseStamped] = []
        self.last_cmd = Twist()
        self.current_pose: Tuple[float, float, float] | None = None
        self.current_twist: Tuple[float, float] | None = None
        self._last_debug = None
        self._last_tick_time = None
        self._pedestrians: List[PedestrianObservation] = []
        self._follower_pose: Tuple[float, float] | None = None
        self._costmap: OccupancyGrid | None = None

        env = PsychologicalEnvironment()
        if env_file:
            env = EnvironmentLoader(env_file).get()
        persona = PersonaLoader(persona_file).get(persona_name)
        self.psych_model = PsychologicalStateModel(persona, env)

        self.model_states_topic = self.declare_parameter(
            'model_states_topic', '/gazebo/model_states'
        ).value
        self.fallback_model_states_topic = self.declare_parameter(
            'fallback_model_states_topic', '/model_states'
        ).value
        self.pedestrian_prefix = self.declare_parameter('pedestrian_prefix', 'pedestrian').value
        self.use_ped_prediction = self.declare_parameter('use_ped_prediction', True).value

        self.model_states_sub = self.create_subscription(
            ModelStates, self.model_states_topic, self._model_states_cb, 10
        )
        self.model_states_sub_fallback = None
        if self.fallback_model_states_topic and self.fallback_model_states_topic != self.model_states_topic:
            self.model_states_sub_fallback = self.create_subscription(
                ModelStates, self.fallback_model_states_topic, self._model_states_cb, 10
            )
        self.follower_sub = None
        if follower_pose_topic:
            self.follower_sub = self.create_subscription(
                PoseStamped, follower_pose_topic, self._follower_cb, 10
            )

        self.costmap_topic = self.declare_parameter(
            'costmap_topic', '/local_costmap/costmap'
        ).value
        self.costmap_sub = self.create_subscription(
            OccupancyGrid, self.costmap_topic, self._costmap_cb, 10
        )

    def _plan_cb(self, msg: Path) -> None:
        self.current_plan = msg.poses

    def _odom_cb(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        yaw = _yaw_from_quat(ori.x, ori.y, ori.z, ori.w)
        self.current_pose = (pos.x, pos.y, yaw)
        self.current_twist = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _follower_cb(self, msg: PoseStamped) -> None:
        self._follower_pose = (msg.pose.position.x, msg.pose.position.y)

    def _costmap_cb(self, msg: OccupancyGrid) -> None:
        self._costmap = msg

    def _model_states_cb(self, msg) -> None:
        if not msg.name:
            return
        pedestrians = []
        for name, pose, twist in zip(msg.name, msg.pose, msg.twist):
            name_str = str(name)
            if not name_str.startswith(str(self.pedestrian_prefix)):
                continue
            pedestrians.append(
                PedestrianObservation(
                    x=pose.position.x,
                    y=pose.position.y,
                    vx=twist.linear.x,
                    vy=twist.linear.y,
                    group_id=self._parse_group_id(name_str),
                )
            )
        self._pedestrians = pedestrians

    def _tick(self) -> None:
        if not self.current_plan or self.current_pose is None:
            return
        if self._goal_reached(self.current_pose, self.current_plan):
            self._publish_stop()
            return
        cmd = self._optimize_command(self.current_pose, self.current_plan)
        if cmd is None:
            return
        cmd = self._apply_min_speed(cmd, self.current_pose, self.current_plan)
        self.command_pub.publish(cmd)
        self.last_cmd = cmd
        self._publish_debug()

    def _optimize_command(self, pose: Tuple[float, float, float],
                          poses: List[PoseStamped]) -> Twist | None:
        x0, y0, theta0 = pose
        if not poses:
            return None
        current_v, current_w = self.current_twist or (self.last_cmd.linear.x, self.last_cmd.angular.z)
        max_dv = self.params.max_accel * self.params.dt
        max_dw = self.params.max_yaw_accel * self.params.dt
        v_min = max(self.params.min_speed, current_v - max_dv)
        v_max = min(self.params.max_speed, current_v + max_dv)
        w_min = max(self.params.min_yaw_rate, current_w - max_dw)
        w_max = min(self.params.max_yaw_rate, current_w + max_dw)
        if v_min > v_max:
            v_min, v_max = v_max, v_min
        if w_min > w_max:
            w_min, w_max = w_max, w_min
        v_samples = max(int(self.params.v_samples), 2)
        w_samples = max(int(self.params.w_samples), 2)
        v_candidates = np.linspace(v_min, v_max, v_samples)
        w_candidates = np.linspace(w_min, w_max, w_samples)

        best_cost = float('inf')
        best_cmd = None
        best_debug = None
        for v in v_candidates:
            for w in w_candidates:
                cost, debug = self._simulate_cost(x0, y0, theta0, v, w, poses)
                if cost < best_cost:
                    best_cost = cost
                    best_cmd = (v, w)
                    best_debug = debug
        if best_cmd is None:
            return None
        cmd = Twist()
        cmd.linear.x = float(best_cmd[0])
        cmd.angular.z = float(best_cmd[1])
        if best_debug is not None:
            self._last_debug = {
                **best_debug,
                'best_cost': best_cost,
                'selected_v': cmd.linear.x,
                'selected_w': cmd.angular.z,
            }
            self._publish_predicted_path(x0, y0, theta0, cmd.linear.x, cmd.angular.z, poses)
        return cmd

    def _simulate_cost(self, x0: float, y0: float, theta0: float, v: float, w: float,
                       poses: List[PoseStamped]) -> Tuple[float, dict]:
        x, y, theta = x0, y0, theta0
        total_cost = 0.0
        prev_v = self.last_cmd.linear.x
        prev_w = self.last_cmd.angular.z
        sum_path = 0.0
        sum_goal = 0.0
        sum_psych = 0.0
        sum_control = 0.0
        sum_smooth = 0.0
        sum_heading = 0.0
        sum_speed = 0.0
        min_dist = float('inf')
        for step in range(self.params.horizon):
            x += v * math.cos(theta) * self.params.dt
            y += v * math.sin(theta) * self.params.dt
            theta += w * self.params.dt
            t = (step + 1) * self.params.dt
            pedestrians = self._predict_pedestrians(t) if self.use_ped_prediction else self._pedestrians
            path_cost = self._distance_to_path(x, y, poses)
            goal_cost = self._distance_to_goal(x, y, poses)
            psych_cost = self.psych_model.total_cost((x, y), theta, pedestrians, self._follower_pose)
            costmap_cost = self._costmap_cost(x, y)
            min_dist = min(min_dist, self._min_ped_distance(x, y, pedestrians))
            heading_cost = self._heading_cost(x, y, theta, poses)
            speed_cost = (v - self.params.target_speed) ** 2
            if min_dist < self.params.min_ped_distance or psych_cost > self.params.max_psych_cost:
                total_cost += self.params.hard_penalty
                continue
            if costmap_cost >= self.params.hard_penalty:
                total_cost += self.params.hard_penalty
                continue
            control_cost = v * v + w * w
            smooth_cost = (v - prev_v) ** 2 + (w - prev_w) ** 2
            weighted_path = self.params.path_weight * path_cost
            weighted_goal = self.params.goal_weight * goal_cost
            weighted_psych = self.params.psych_weight * psych_cost
            weighted_control = self.params.control_weight * control_cost
            weighted_smooth = self.params.smooth_weight * smooth_cost
            weighted_heading = self.params.heading_weight * heading_cost
            weighted_speed = self.params.speed_weight * speed_cost
            total_cost += (
                self.params.path_weight * path_cost
                + self.params.goal_weight * goal_cost
                + self.params.psych_weight * psych_cost
                + costmap_cost
                + self.params.heading_weight * heading_cost
                + self.params.speed_weight * speed_cost
                + self.params.control_weight * control_cost
                + self.params.smooth_weight * smooth_cost
            )
            sum_path += weighted_path
            sum_goal += weighted_goal
            sum_psych += weighted_psych
            sum_heading += weighted_heading
            sum_speed += weighted_speed
            sum_control += weighted_control
            sum_smooth += weighted_smooth
            prev_v = v
            prev_w = w
        debug = {
            'path_cost': sum_path,
            'goal_cost': sum_goal,
            'psych_cost': sum_psych,
            'heading_cost': sum_heading,
            'speed_cost': sum_speed,
            'control_cost': sum_control,
            'smooth_cost': sum_smooth,
            'min_ped_distance': min_dist,
            'ped_count': float(len(self._pedestrians)),
        }
        return total_cost, debug

    def _distance_to_goal(self, x: float, y: float, poses: List[PoseStamped]) -> float:
        goal = poses[-1].pose.position
        return (x - goal.x) ** 2 + (y - goal.y) ** 2

    def _heading_cost(self, x: float, y: float, theta: float, poses: List[PoseStamped]) -> float:
        heading = self._path_heading(x, y, poses)
        if heading is None:
            return 0.0
        delta = _wrap_angle(theta - heading)
        return delta * delta

    def _distance_to_path(self, x: float, y: float, poses: List[PoseStamped]) -> float:
        best = float('inf')
        for pose in poses:
            dx = x - pose.pose.position.x
            dy = y - pose.pose.position.y
            dist = dx * dx + dy * dy
            if dist < best:
                best = dist
        return best

    def _parse_group_id(self, name: str) -> int:
        if '_g' not in name:
            return -1
        tail = name.split('_g', 1)[1]
        digits = ''.join(ch for ch in tail if ch.isdigit())
        return int(digits) if digits else -1

    def _min_ped_distance(self, x: float, y: float, pedestrians: List[PedestrianObservation] | None = None) -> float:
        pedestrians = pedestrians if pedestrians is not None else self._pedestrians
        if not pedestrians:
            return float('inf')
        return min(math.hypot(x - p.x, y - p.y) for p in pedestrians)

    def _predict_pedestrians(self, dt: float) -> List[PedestrianObservation]:
        if dt <= 0.0 or not self._pedestrians:
            return list(self._pedestrians)
        predicted = []
        for ped in self._pedestrians:
            predicted.append(
                PedestrianObservation(
                    x=ped.x + ped.vx * dt,
                    y=ped.y + ped.vy * dt,
                    vx=ped.vx,
                    vy=ped.vy,
                    group_id=ped.group_id,
                )
            )
        return predicted

    def _costmap_cost(self, x: float, y: float) -> float:
        if self._costmap is None:
            return 0.0
        info = self._costmap.info
        gx = int((x - info.origin.position.x) / info.resolution)
        gy = int((y - info.origin.position.y) / info.resolution)
        if gx < 0 or gy < 0 or gx >= info.width or gy >= info.height:
            return float(self.params.costmap_outside_penalty)
        idx = gy * info.width + gx
        val = self._costmap.data[idx]
        if val < 0:
            return float(self.params.costmap_unknown_penalty)
        if val >= int(self.params.costmap_obstacle_threshold):
            return float(self.params.hard_penalty)
        return float(self.params.costmap_cost_scale) * (val / 100.0)

    def _goal_reached(self, pose: Tuple[float, float, float], poses: List[PoseStamped]) -> bool:
        if not poses:
            return False
        gx = poses[-1].pose.position.x
        gy = poses[-1].pose.position.y
        return math.hypot(pose[0] - gx, pose[1] - gy) <= self.params.goal_tolerance

    def _apply_min_speed(self, cmd: Twist, pose: Tuple[float, float, float],
                         poses: List[PoseStamped]) -> Twist:
        if not poses:
            return cmd
        if self._goal_reached(pose, poses):
            return cmd
        if abs(cmd.linear.x) < self.params.min_command_speed:
            cmd.linear.x = math.copysign(self.params.min_command_speed, cmd.linear.x or 1.0)
        return cmd

    def _publish_stop(self) -> None:
        cmd = Twist()
        self.command_pub.publish(cmd)
        self.last_cmd = cmd

    def _path_heading(self, x: float, y: float, poses: List[PoseStamped]) -> float | None:
        if len(poses) < 2:
            return None
        closest_idx = self._closest_index(x, y, poses)
        look_idx = self._lookahead_index(closest_idx, poses, self.params.lookahead_distance)
        if look_idx <= 0 or look_idx >= len(poses):
            look_idx = min(max(closest_idx + 1, 1), len(poses) - 1)
        dx = poses[look_idx].pose.position.x - poses[look_idx - 1].pose.position.x
        dy = poses[look_idx].pose.position.y - poses[look_idx - 1].pose.position.y
        if abs(dx) + abs(dy) < 1e-6:
            return None
        return math.atan2(dy, dx)

    def _closest_index(self, x: float, y: float, poses: List[PoseStamped]) -> int:
        best_idx = 0
        best = float('inf')
        for idx, pose in enumerate(poses):
            dx = x - pose.pose.position.x
            dy = y - pose.pose.position.y
            dist = dx * dx + dy * dy
            if dist < best:
                best = dist
                best_idx = idx
        return best_idx

    def _lookahead_index(self, start_idx: int, poses: List[PoseStamped], lookahead: float) -> int:
        if lookahead <= 0.0:
            return start_idx
        dist = 0.0
        for idx in range(start_idx, len(poses) - 1):
            dx = poses[idx + 1].pose.position.x - poses[idx].pose.position.x
            dy = poses[idx + 1].pose.position.y - poses[idx].pose.position.y
            dist += math.hypot(dx, dy)
            if dist >= lookahead:
                return idx + 1
        return len(poses) - 1

    def _publish_predicted_path(self, x0: float, y0: float, theta0: float,
                                 v: float, w: float, poses: List[PoseStamped]) -> None:
        if not poses:
            return
        path = Path()
        path.header = poses[0].header
        x, y, theta = x0, y0, theta0
        for _ in range(self.params.horizon):
            x += v * math.cos(theta) * self.params.dt
            y += v * math.sin(theta) * self.params.dt
            theta += w * self.params.dt
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            path.poses.append(pose)
        self.predicted_pub.publish(path)

    def _publish_debug(self) -> None:
        if not self._last_debug:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        rate = 0.0
        if self._last_tick_time is not None:
            dt = now - self._last_tick_time
            if dt > 1e-6:
                rate = 1.0 / dt
        self._last_tick_time = now
        msg = Float32MultiArray()
        msg.data = [
            float(self._last_debug.get('best_cost', 0.0)),
            float(self._last_debug.get('path_cost', 0.0)),
            float(self._last_debug.get('goal_cost', 0.0)),
            float(self._last_debug.get('psych_cost', 0.0)),
            float(self._last_debug.get('heading_cost', 0.0)),
            float(self._last_debug.get('speed_cost', 0.0)),
            float(self._last_debug.get('control_cost', 0.0)),
            float(self._last_debug.get('smooth_cost', 0.0)),
            float(self._last_debug.get('min_ped_distance', 0.0)),
            float(self._last_debug.get('ped_count', 0.0)),
            float(self._last_debug.get('selected_v', 0.0)),
            float(self._last_debug.get('selected_w', 0.0)),
            float(rate),
        ]
        self.debug_pub.publish(msg)


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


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
