import math
import random
from dataclasses import dataclass
from functools import partial
from typing import List, Tuple

import rclpy
from gazebo_msgs.msg import EntityState, ModelState
from gazebo_msgs.srv import SetEntityState, SetModelState, SpawnEntity
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.task import Future


@dataclass
class PedestrianPath:
    name: str
    center: Tuple[float, float]
    radius: float
    speed: float
    phase: float
    group_id: int
    last_x: float | None = None
    last_y: float | None = None
    yaw: float = 0.0


@dataclass
class FollowerState:
    name: str
    x: float
    y: float
    yaw: float
    camera_name: str | None = None


def _yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


class CrowdSimulator(Node):
    def __init__(self) -> None:
        super().__init__('crowd_simulator')
        self.seed = self.declare_parameter('seed', 42).value
        self.count = self.declare_parameter('count', 12).value
        self.prefix = self.declare_parameter('prefix', 'pedestrian').value
        self.group_probability = self.declare_parameter('group_probability', 0.4).value
        self.group_min_size = self.declare_parameter('group_min_size', 2).value
        self.group_max_size = self.declare_parameter('group_max_size', 4).value
        self.center = self.declare_parameter('center', [0.0, 0.0]).value
        self.radius_min = self.declare_parameter('radius_min', 3.0).value
        self.radius_max = self.declare_parameter('radius_max', 6.0).value
        self.speed_mean = self.declare_parameter('speed_mean', 1.2).value
        self.speed_std = self.declare_parameter('speed_std', 0.2).value
        self.body_radius = self.declare_parameter('body_radius', 0.25).value
        self.height = self.declare_parameter('height', 1.7).value
        self.update_rate = self.declare_parameter('update_rate', 10.0).value
        self.spawn_on_start = self.declare_parameter('spawn_on_start', True).value
        self.state_service = self.declare_parameter('state_service', 'auto').value
        self.enable_collision = self.declare_parameter('enable_collision', False).value
        self.static_model = self.declare_parameter('static_model', True).value
        self.disable_gravity = self.declare_parameter('disable_gravity', True).value
        self.model_style = self.declare_parameter('model_style', 'cylinder').value
        self.model_uri = self.declare_parameter('model_uri', 'model://walking_person').value
        default_yaw_offset = 0.0
        model_style = str(self.model_style).lower()
        model_uri = str(self.model_uri).lower()
        if model_style == 'gazebo_model' and 'walking_person' in model_uri:
            default_yaw_offset = -1.5708
        self.yaw_offset = float(self.declare_parameter('yaw_offset', default_yaw_offset).value)

        self.enable_followers = self.declare_parameter('enable_followers', False).value
        self.followers_count = int(self.declare_parameter('followers_count', 1).value)
        self.follower_prefix = self.declare_parameter('follower_prefix', 'follower').value
        self.follower_distance = float(self.declare_parameter('follower_distance', 1.4).value)
        self.follower_lateral = float(self.declare_parameter('follower_lateral', 0.6).value)
        self.follower_speed = float(self.declare_parameter('follower_speed', 1.0).value)
        self.follower_height = float(self.declare_parameter('follower_height', 1.7).value)
        self.enable_follower_camera = bool(self.declare_parameter('enable_follower_camera', False).value)
        self.follower_camera_fov = float(self.declare_parameter('follower_camera_fov', 2.2).value)
        self.follower_camera_topic = self.declare_parameter(
            'follower_camera_topic', '/follower/camera/image_raw'
        ).value
        self.follower_camera_info_topic = self.declare_parameter(
            'follower_camera_info_topic', '/follower/camera/camera_info'
        ).value
        self.odom_topic = self.declare_parameter('odom_topic', '/odom').value

        self.random = random.Random(self.seed)
        self.pedestrians: List[PedestrianPath] = []
        self.followers: List[FollowerState] = []
        self._spawned_models = set()
        self._state_service = None
        self._last_state_error_ns = 0
        self._state_error_interval_ns = int(5e9)
        self._robot_pose = (0.0, 0.0, 0.0)

        self.spawn_client = self.create_client(SpawnEntity, '/spawn_entity')
        self.set_state_client = self.create_client(SetModelState, '/gazebo/set_model_state')
        self.set_entity_client = self.create_client(SetEntityState, '/gazebo/set_entity_state')

        self.odom_sub = self.create_subscription(Odometry, self.odom_topic, self._odom_cb, 10)
        self.follower_pose_pub = self.create_publisher(PoseStamped, '/follower_pose', 10)

        self._init_paths()
        self._init_followers()
        self._spawned = False
        self.spawn_timer = self.create_timer(1.0, self._maybe_spawn)
        self.update_timer = self.create_timer(1.0 / max(self.update_rate, 1.0), self._update_positions)

    def _init_paths(self) -> None:
        center_x, center_y = float(self.center[0]), float(self.center[1])
        remaining = int(self.count)
        group_id = 0
        index = 0
        while remaining > 0:
            if remaining >= self.group_min_size and self.random.random() < self.group_probability:
                group_size = self.random.randint(self.group_min_size, min(self.group_max_size, remaining))
                radius = self.random.uniform(self.radius_min, self.radius_max)
                speed = max(0.4, self.random.gauss(self.speed_mean, self.speed_std))
                phase = self.random.uniform(0.0, 2.0 * math.pi)
                for member in range(group_size):
                    name = f"{self.prefix}_g{group_id}_{index}"
                    offset = 0.15 * member
                    self.pedestrians.append(
                        PedestrianPath(
                            name=name,
                            center=(center_x, center_y),
                            radius=radius + offset,
                            speed=speed,
                            phase=phase + 0.3 * member,
                            group_id=group_id,
                        )
                    )
                    index += 1
                remaining -= group_size
                group_id += 1
            else:
                radius = self.random.uniform(self.radius_min, self.radius_max)
                speed = max(0.4, self.random.gauss(self.speed_mean, self.speed_std))
                phase = self.random.uniform(0.0, 2.0 * math.pi)
                name = f"{self.prefix}_{index}"
                self.pedestrians.append(
                    PedestrianPath(
                        name=name,
                        center=(center_x, center_y),
                        radius=radius,
                        speed=speed,
                        phase=phase,
                        group_id=-1,
                    )
                )
                index += 1
                remaining -= 1

    def _build_sdf(self, name: str) -> str:
        if str(self.model_style).lower() == 'gazebo_model' and self.model_uri:
            return self._build_model_include_sdf(name, self.model_uri)
        radius = float(self.body_radius)
        height = float(self.height)
        static_value = 'true' if self.static_model else 'false'
        gravity_value = 'false' if self.disable_gravity else 'true'
        collision_block = ''
        if self.enable_collision:
            collision_block = f"""
      <collision name="collision">
        <geometry>
          <cylinder>
            <radius>{radius}</radius>
            <length>{height}</length>
          </cylinder>
        </geometry>
      </collision>"""
        return f"""
<sdf version="1.6">
  <model name="{name}">
    <static>{static_value}</static>
    <link name="link">
      <gravity>{gravity_value}</gravity>
      <pose>0 0 {height / 2.0} 0 0 0</pose>
      <inertial>
        <mass>20.0</mass>
        <inertia>
          <ixx>1.0</ixx>
          <iyy>1.0</iyy>
          <izz>1.0</izz>
        </inertia>
      </inertial>
      {collision_block}
      <visual name="visual">
        <geometry>
          <cylinder>
            <radius>{radius}</radius>
            <length>{height}</length>
          </cylinder>
        </geometry>
        <material>
          <ambient>0.2 0.7 0.2 1</ambient>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""

    def _build_model_include_sdf(self, name: str, uri: str) -> str:
        static_value = 'true' if self.static_model else 'false'
        return f"""
<sdf version="1.6">
  <model name="{name}">
    <static>{static_value}</static>
    <include>
      <uri>{uri}</uri>
    </include>
  </model>
</sdf>
"""

    def _build_camera_sdf(self, name: str) -> str:
        return f"""
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <pose>0 0 0 0 0 0</pose>
      <sensor name="follower_camera" type="camera">
        <always_on>true</always_on>
        <update_rate>15.0</update_rate>
        <camera>
          <horizontal_fov>{self.follower_camera_fov}</horizontal_fov>
          <image>
            <width>640</width>
            <height>480</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.1</near>
            <far>30.0</far>
          </clip>
        </camera>
        <plugin name="follower_camera_plugin" filename="libgazebo_ros_camera.so">
          <ros>
            <remapping>~/image_raw:={self.follower_camera_topic}</remapping>
            <remapping>~/camera_info:={self.follower_camera_info_topic}</remapping>
          </ros>
          <frame_name>{name}_optical</frame_name>
        </plugin>
      </sensor>
    </link>
  </model>
</sdf>
"""

    def _init_followers(self) -> None:
        if not self.enable_followers or self.followers_count <= 0:
            return
        for idx in range(self.followers_count):
            name = f"{self.follower_prefix}_{idx}"
            camera_name = None
            if self.enable_follower_camera and idx == 0:
                camera_name = f"{name}_camera"
            self.followers.append(FollowerState(name=name, x=0.0, y=0.0, yaw=0.0, camera_name=camera_name))

    def _maybe_spawn(self) -> None:
        if self._spawned or not self.spawn_on_start:
            return
        if not self.spawn_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn('Waiting for /spawn_entity service...')
            return
        for ped in self.pedestrians:
            req = SpawnEntity.Request()
            req.name = ped.name
            req.xml = self._build_sdf(ped.name)
            req.reference_frame = 'world'
            req.initial_pose = Pose()
            x0 = ped.center[0] + ped.radius * math.cos(ped.phase)
            y0 = ped.center[1] + ped.radius * math.sin(ped.phase)
            yaw0 = ped.phase + math.pi / 2.0 + self.yaw_offset
            qx, qy, qz, qw = _yaw_to_quat(yaw0)
            req.initial_pose.position.x = x0
            req.initial_pose.position.y = y0
            req.initial_pose.position.z = 0.0
            req.initial_pose.orientation.x = qx
            req.initial_pose.orientation.y = qy
            req.initial_pose.orientation.z = qz
            req.initial_pose.orientation.w = qw
            ped.last_x = x0
            ped.last_y = y0
            ped.yaw = yaw0
            future = self.spawn_client.call_async(req)
            future.add_done_callback(partial(self._handle_spawn_response, ped.name))
        for follower in self.followers:
            req = SpawnEntity.Request()
            req.name = follower.name
            req.xml = self._build_sdf(follower.name)
            req.reference_frame = 'world'
            req.initial_pose = Pose()
            req.initial_pose.position.x = follower.x
            req.initial_pose.position.y = follower.y
            req.initial_pose.position.z = 0.0
            future = self.spawn_client.call_async(req)
            future.add_done_callback(partial(self._handle_spawn_response, follower.name))
            if follower.camera_name:
                cam_req = SpawnEntity.Request()
                cam_req.name = follower.camera_name
                cam_req.xml = self._build_camera_sdf(follower.camera_name)
                cam_req.reference_frame = 'world'
                cam_req.initial_pose = Pose()
                cam_req.initial_pose.position.x = follower.x
                cam_req.initial_pose.position.y = follower.y
                cam_req.initial_pose.position.z = self.follower_height
                cam_future = self.spawn_client.call_async(cam_req)
                cam_future.add_done_callback(partial(self._handle_spawn_response, follower.camera_name))
        self._spawned = True
        self.get_logger().info(f'Spawned {len(self.pedestrians)} pedestrians')
        if self.followers:
            self.get_logger().info(f'Spawned {len(self.followers)} followers')

    def _handle_spawn_response(self, name: str, future: Future) -> None:
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            self._throttled_warn(f'Failed to spawn {name}: {exc}')
            return
        if not response.success:
            self._throttled_warn(f'Failed to spawn {name}: {response.status_message}')
            return
        self._spawned_models.add(name)

    def _select_state_service(self) -> None:
        if self._state_service is not None:
            return
        choice = str(self.state_service).lower()
        if choice == 'entity':
            if self.set_entity_client.wait_for_service(timeout_sec=0.2):
                self._state_service = 'entity'
                self.get_logger().info('Using /gazebo/set_entity_state')
            else:
                self._throttled_warn('Waiting for /gazebo/set_entity_state service...')
            return
        if choice == 'model':
            if self.set_state_client.wait_for_service(timeout_sec=0.2):
                self._state_service = 'model'
                self.get_logger().info('Using /gazebo/set_model_state')
            else:
                self._throttled_warn('Waiting for /gazebo/set_model_state service...')
            return
        if self.set_entity_client.wait_for_service(timeout_sec=0.2):
            self._state_service = 'entity'
            self.get_logger().info('Using /gazebo/set_entity_state')
        elif self.set_state_client.wait_for_service(timeout_sec=0.2):
            self._state_service = 'model'
            self.get_logger().info('Using /gazebo/set_model_state')
        else:
            self._throttled_warn('Waiting for /gazebo/set_entity_state or /gazebo/set_model_state service...')

    def _handle_state_response(self, future: Future) -> None:
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            self._throttled_warn(f'State update failed: {exc}')
            if str(self.state_service).lower() == 'auto':
                self._state_service = None
            return
        if not response.success:
            message = getattr(response, 'status_message', 'success=false')
            self._throttled_warn(f'State update rejected: {message}')
            if str(self.state_service).lower() == 'auto':
                self._state_service = None

    def _throttled_warn(self, message: str) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_state_error_ns < self._state_error_interval_ns:
            return
        self._last_state_error_ns = now_ns
        self.get_logger().warn(message)

    def _update_positions(self) -> None:
        if not self._spawned:
            return
        self._select_state_service()
        if self._state_service is None:
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        for ped in self.pedestrians:
            if self._spawned_models and ped.name not in self._spawned_models:
                continue
            angle = ped.phase + (ped.speed / max(ped.radius, 1e-3)) * now
            x = ped.center[0] + ped.radius * math.cos(angle)
            y = ped.center[1] + ped.radius * math.sin(angle)
            yaw = ped.yaw
            if ped.last_x is not None and ped.last_y is not None:
                dx = x - ped.last_x
                dy = y - ped.last_y
                if abs(dx) > 1e-6 or abs(dy) > 1e-6:
                    yaw = math.atan2(dy, dx) + self.yaw_offset
            else:
                yaw = angle + math.pi / 2.0 + self.yaw_offset
            qx, qy, qz, qw = _yaw_to_quat(yaw)
            ped.last_x = x
            ped.last_y = y
            ped.yaw = yaw

            if self._state_service == 'model':
                state = ModelState()
                state.model_name = ped.name
                state.pose.position.x = x
                state.pose.position.y = y
                state.pose.position.z = 0.0
                state.pose.orientation.x = qx
                state.pose.orientation.y = qy
                state.pose.orientation.z = qz
                state.pose.orientation.w = qw
                state.reference_frame = ''

                req = SetModelState.Request()
                req.model_state = state
                future = self.set_state_client.call_async(req)
                future.add_done_callback(self._handle_state_response)
            else:
                state = EntityState()
                state.name = ped.name
                state.pose.position.x = x
                state.pose.position.y = y
                state.pose.position.z = 0.0
                state.pose.orientation.x = qx
                state.pose.orientation.y = qy
                state.pose.orientation.z = qz
                state.pose.orientation.w = qw
                state.reference_frame = ''

                req = SetEntityState.Request()
                req.state = state
                future = self.set_entity_client.call_async(req)
                future.add_done_callback(self._handle_state_response)

        if self.followers:
            dt = 1.0 / max(self.update_rate, 1.0)
            rx, ry, ryaw = self._robot_pose
            for idx, follower in enumerate(self.followers):
                lateral = (idx - (len(self.followers) - 1) * 0.5) * self.follower_lateral
                target_x = rx - self.follower_distance * math.cos(ryaw) - lateral * math.sin(ryaw)
                target_y = ry - self.follower_distance * math.sin(ryaw) + lateral * math.cos(ryaw)
                dx = target_x - follower.x
                dy = target_y - follower.y
                dist = math.hypot(dx, dy)
                if dist > 1e-3:
                    step = min(self.follower_speed * dt, dist)
                    follower.x += step * dx / dist
                    follower.y += step * dy / dist
                follower.yaw = math.atan2(ry - follower.y, rx - follower.x)
                qx, qy, qz, qw = _yaw_to_quat(follower.yaw)

                self._set_entity_pose(follower.name, follower.x, follower.y, 0.0, qx, qy, qz, qw)
                if follower.camera_name:
                    self._set_entity_pose(
                        follower.camera_name,
                        follower.x,
                        follower.y,
                        self.follower_height,
                        qx,
                        qy,
                        qz,
                        qw,
                    )

            pose_msg = PoseStamped()
            pose_msg.header.frame_id = 'odom'
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.pose.position.x = self.followers[0].x
            pose_msg.pose.position.y = self.followers[0].y
            pose_msg.pose.position.z = 0.0
            pose_msg.pose.orientation.x = 0.0
            pose_msg.pose.orientation.y = 0.0
            pose_msg.pose.orientation.z = math.sin(self.followers[0].yaw * 0.5)
            pose_msg.pose.orientation.w = math.cos(self.followers[0].yaw * 0.5)
            self.follower_pose_pub.publish(pose_msg)

    def _set_entity_pose(
        self,
        name: str,
        x: float,
        y: float,
        z: float,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
    ) -> None:
        if self._state_service == 'model':
            state = ModelState()
            state.model_name = name
            state.pose.position.x = x
            state.pose.position.y = y
            state.pose.position.z = z
            state.pose.orientation.x = qx
            state.pose.orientation.y = qy
            state.pose.orientation.z = qz
            state.pose.orientation.w = qw
            state.reference_frame = ''

            req = SetModelState.Request()
            req.model_state = state
            future = self.set_state_client.call_async(req)
            future.add_done_callback(self._handle_state_response)
        else:
            state = EntityState()
            state.name = name
            state.pose.position.x = x
            state.pose.position.y = y
            state.pose.position.z = z
            state.pose.orientation.x = qx
            state.pose.orientation.y = qy
            state.pose.orientation.z = qz
            state.pose.orientation.w = qw
            state.reference_frame = ''

            req = SetEntityState.Request()
            req.state = state
            future = self.set_entity_client.call_async(req)
            future.add_done_callback(self._handle_state_response)

    def _odom_cb(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._robot_pose = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw,
        )


def main() -> None:
    rclpy.init()
    node = CrowdSimulator()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
