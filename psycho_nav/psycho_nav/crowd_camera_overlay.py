from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import rclpy
from cv_bridge import CvBridge
from gazebo_msgs.msg import ModelStates
from image_geometry import PinholeCameraModel
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
from geometry_msgs.msg import PointStamped


class CrowdCameraOverlay(Node):
    def __init__(self) -> None:
        super().__init__('crowd_camera_overlay')
        self.image_topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        self.camera_info_topic = self.declare_parameter('camera_info_topic', '/camera/camera_info').value
        self.model_states_topic = self.declare_parameter('model_states_topic', '/gazebo/model_states').value
        self.fallback_model_states_topic = self.declare_parameter('fallback_model_states_topic', '/model_states').value
        self.model_frame = self.declare_parameter('model_frame', 'odom').value
        self.camera_frame = self.declare_parameter('camera_frame', 'camera_optical_link').value
        self.pedestrian_prefix = self.declare_parameter('pedestrian_prefix', 'pedestrian').value
        self.follower_prefix = self.declare_parameter('follower_prefix', 'follower').value
        self.ped_height = float(self.declare_parameter('ped_height', 1.7).value)
        self.ped_radius = float(self.declare_parameter('ped_radius', 0.3).value)
        self.draw_individuals = bool(self.declare_parameter('draw_individuals', True).value)
        self.draw_groups = bool(self.declare_parameter('draw_groups', True).value)

        self.bridge = CvBridge()
        self.camera_model = PinholeCameraModel()
        self.have_camera_info = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._pedestrians: List[Tuple[str, float, float]] = []

        self.image_sub = self.create_subscription(Image, self.image_topic, self._image_cb, 10)
        self.info_sub = self.create_subscription(CameraInfo, self.camera_info_topic, self._info_cb, 10)
        self.model_sub = self.create_subscription(ModelStates, self.model_states_topic, self._model_cb, 10)
        self.model_sub_fallback = None
        if self.fallback_model_states_topic and self.fallback_model_states_topic != self.model_states_topic:
            self.model_sub_fallback = self.create_subscription(
                ModelStates, self.fallback_model_states_topic, self._model_cb, 10
            )

        self.overlay_pub = self.create_publisher(Image, '/camera/overlay/image', 10)

    def _info_cb(self, msg: CameraInfo) -> None:
        self.camera_model.fromCameraInfo(msg)
        self.have_camera_info = True

    def _model_cb(self, msg: ModelStates) -> None:
        pedestrians = []
        for name, pose in zip(msg.name, msg.pose):
            name_str = str(name)
            if not (name_str.startswith(self.pedestrian_prefix) or name_str.startswith(self.follower_prefix)):
                continue
            pedestrians.append((name_str, pose.position.x, pose.position.y))
        self._pedestrians = pedestrians

    def _image_cb(self, msg: Image) -> None:
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'Failed to decode image: {exc}')
            return

        if not self.have_camera_info or not self._pedestrians:
            self._publish_image(cv_image, msg.header)
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                self.camera_frame, self.model_frame, rclpy.time.Time()
            )
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'TF unavailable ({self.model_frame} -> {self.camera_frame}): {exc}')
            self._publish_image(cv_image, msg.header)
            return

        individual_boxes = []
        group_boxes: Dict[int, List[Tuple[int, int, int, int]]] = {}

        for name, x, y in self._pedestrians:
            box = self._project_pedestrian(transform, x, y)
            if box is None:
                continue
            group_id = _parse_group_id(name)
            individual_boxes.append((box, group_id))
            if group_id >= 0:
                group_boxes.setdefault(group_id, []).append(box)

        if self.draw_groups:
            for boxes in group_boxes.values():
                merged = _merge_boxes(boxes)
                if merged:
                    _draw_box(cv_image, merged, (0, 220, 0))

        if self.draw_individuals:
            for box, group_id in individual_boxes:
                color = (0, 200, 255) if group_id >= 0 else (0, 0, 255)
                _draw_box(cv_image, box, color)

        self._publish_image(cv_image, msg.header)

    def _publish_image(self, cv_image, header) -> None:
        out_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
        out_msg.header = header
        self.overlay_pub.publish(out_msg)

    def _project_pedestrian(self, transform, x: float, y: float) -> Tuple[int, int, int, int] | None:
        top = self._project_point(transform, x, y, self.ped_height)
        bottom = self._project_point(transform, x, y, 0.0)
        if top is None or bottom is None:
            return None

        r = self.ped_radius
        side_points = [
            self._project_point(transform, x + r, y, self.ped_height * 0.5),
            self._project_point(transform, x - r, y, self.ped_height * 0.5),
            self._project_point(transform, x, y + r, self.ped_height * 0.5),
            self._project_point(transform, x, y - r, self.ped_height * 0.5),
        ]
        pixels = [p for p in [top, bottom, *side_points] if p is not None]
        if not pixels:
            return None
        u_vals = [p[0] for p in pixels]
        v_vals = [p[1] for p in pixels]
        u_min = max(min(u_vals), 0)
        v_min = max(min(v_vals), 0)
        u_max = max(u_vals)
        v_max = max(v_vals)
        if u_max - u_min < 2 or v_max - v_min < 2:
            return None
        return int(u_min), int(v_min), int(u_max), int(v_max)

    def _project_point(self, transform, x: float, y: float, z: float) -> Tuple[float, float] | None:
        point = PointStamped()
        point.header.frame_id = str(self.model_frame)
        point.header.stamp = self.get_clock().now().to_msg()
        point.point.x = float(x)
        point.point.y = float(y)
        point.point.z = float(z)
        cam_point = do_transform_point(point, transform)
        if cam_point.point.z <= 0.05:
            return None
        u, v = self.camera_model.project3dToPixel(
            (cam_point.point.x, cam_point.point.y, cam_point.point.z)
        )
        return float(u), float(v)


def _parse_group_id(name: str) -> int:
    if '_g' not in name:
        return -1
    tail = name.split('_g', 1)[1]
    digits = ''.join(ch for ch in tail if ch.isdigit())
    return int(digits) if digits else -1


def _merge_boxes(boxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int] | None:
    if not boxes:
        return None
    u_min = min(b[0] for b in boxes)
    v_min = min(b[1] for b in boxes)
    u_max = max(b[2] for b in boxes)
    v_max = max(b[3] for b in boxes)
    return u_min, v_min, u_max, v_max


def _draw_box(image, box: Tuple[int, int, int, int], color: Tuple[int, int, int]) -> None:
    u_min, v_min, u_max, v_max = box
    u_min = max(u_min, 0)
    v_min = max(v_min, 0)
    u_max = min(u_max, image.shape[1] - 1)
    v_max = min(v_max, image.shape[0] - 1)
    cv2.rectangle(image, (u_min, v_min), (u_max, v_max), color, 2)


def main() -> None:
    rclpy.init()
    node = CrowdCameraOverlay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
