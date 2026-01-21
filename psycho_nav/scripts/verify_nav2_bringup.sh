#!/usr/bin/env bash
set -euo pipefail

export ROS_LOG_DIR="${ROS_LOG_DIR:-$PWD/log/ros}"
if [[ -n "${COLCON_TRACE:-}" ]]; then
  set -x
fi

if [[ ! -d "$ROS_LOG_DIR" ]]; then
  echo "ROS_LOG_DIR does not exist: $ROS_LOG_DIR" >&2
  exit 1
fi

latest_run_dir=$(
  find "$ROS_LOG_DIR" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
)
if [[ -n "$latest_run_dir" ]]; then
  target_dir="$latest_run_dir"
else
  target_dir="$ROS_LOG_DIR"
fi

mapfile -t log_files < <(find "$target_dir" -maxdepth 1 -type f -print)
if [[ ${#log_files[@]} -eq 0 ]]; then
  echo "No log files found under $target_dir" >&2
  exit 1
fi

optional_patterns=(
  "Managed nodes are active"
  "Using default_nav_to_pose_bt_xml"
  "Using default_nav_through_poses_bt_xml"
  "Initialized behaviour tree"
)

for pattern in "${optional_patterns[@]}"; do
  if ! grep -E "$pattern" "${log_files[@]}" > /dev/null; then
    echo "Warning: optional log pattern not found: $pattern" >&2
  fi
done

forbidden_patterns=(
  "Node not recognized"
  "Exception when loading BT"
)

ros2 daemon stop >/dev/null 2>&1 || true
ros2 daemon start >/dev/null 2>&1 || true

if ! ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q "active \\[3\\]"; then
  echo "bt_navigator is not active [3]" >&2
  exit 1
fi

if ! ros2 service list 2>/dev/null | grep -qx "/lifecycle_manager_navigation/manage_nodes"; then
  echo "Missing /lifecycle_manager_navigation/manage_nodes service" >&2
  exit 1
fi

action_list=$(ros2 action list 2>/dev/null)
if ! grep -qx "/navigate_to_pose" <<< "$action_list"; then
  echo "Missing /navigate_to_pose action" >&2
  exit 1
fi
if ! grep -qx "/navigate_through_poses" <<< "$action_list"; then
  echo "Missing /navigate_through_poses action" >&2
  exit 1
fi

node_list=$(ros2 node list 2>/dev/null)
duplicate_nodes=$(printf '%s\n' "$node_list" | sort | uniq -d | tr -d '\r')
if [[ -n "$duplicate_nodes" ]]; then
  echo "Duplicate node names detected:" >&2
  printf '%s\n' "$duplicate_nodes" >&2
  ros2 node list 2>/dev/null | sort | uniq -d
  pgrep -af "ros2 launch|gzserver|gzclient|robot_state_publisher|nav2_|slam_toolbox|psycho_nav" || true
  lsof -i :11345 || true
  exit 1
fi
if ! grep -q "/bt_navigator_navigate_to_pose_rclcpp_node" <<< "$node_list"; then
  echo "Warning: missing /bt_navigator_navigate_to_pose_rclcpp_node" >&2
fi
if ! grep -q "/bt_navigator_navigate_through_poses_rclcpp_node" <<< "$node_list"; then
  echo "Warning: missing /bt_navigator_navigate_through_poses_rclcpp_node" >&2
fi

for pattern in "${forbidden_patterns[@]}"; do
  if grep -E "$pattern" "${log_files[@]}" > /dev/null; then
    echo "Warning: forbidden log pattern found: $pattern" >&2
  fi
done

echo "Nav2 bringup verification passed using logs in: $target_dir"
