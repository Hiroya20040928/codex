# psycho_nav

Psychology-aware, two-layer MPC navigation stack for the Agilex LIMO mobile
base. The stack extends Nav2 with a long-horizon planner that modulates robot
behavior according to a parameterized pedestrian psychology model extracted from
established crowd-dynamics literature (e.g., Helbing & Molnár social-force
model, Hall's proxemics, Moussaïd anticipatory gap models). The lower layer runs
an MPC that respects Agilex LIMO kinematics and connects to Nav2 for localization
via SLAM.

## Features

* Persona-aware psychological state estimation configurable via YAML
* Long-horizon planner that biases waypoint selection with psychological costs
* Short-horizon MPC for executable trajectories with dynamic feasibility
* Gazebo tourist-square world for evaluation with Nav2 + SLAM
* Path visualization publisher that renders the MPC solution in red

## Usage

```bash
colcon build --packages-select psycho_nav
. install/setup.bash
ros2 launch psycho_nav gazebo_nav2.launch.py persona:=youth_female
```

Psychological MPC stack with crowd simulator enabled:

```bash
ros2 launch psycho_nav psychological_mpc.launch.py persona:=youth_female
```

See the launch file for arguments to switch personas, enable real hardware, or
adjust SLAM parameters.

## Verification

Copy/paste (all-in-one):

```bash
# Terminal A (launch)
colcon build --packages-select psycho_nav
. install/setup.bash
export ROS_LOG_DIR=$PWD/log/ros
ros2 launch psycho_nav gazebo_nav2.launch.py gazebo_gui:=false

# Terminal B (verify)
. install/setup.bash
ros2 node list | grep lifecycle_manager
ros2 node list | grep bt_navigator
ros2 lifecycle get /bt_navigator
ros2 service list | grep -qx "/lifecycle_manager_navigation/manage_nodes"
ros2 action list | grep -qx "/navigate_to_pose"
ros2 action list | grep -qx "/navigate_through_poses"
ros2 daemon stop; ros2 daemon start
ros2 node list | sort | uniq -d

# Check newest logs only
latest_run_dir=$(find "$ROS_LOG_DIR" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)
if [ -n "$latest_run_dir" ]; then
  target_dir="$latest_run_dir"
else
  target_dir="$ROS_LOG_DIR"
fi
grep -E "Managed nodes are active|bringup complete|Initialized behaviour tree|Using default_nav_to_pose_bt_xml|Using default_nav_through_poses_bt_xml" "$target_dir"/*

# Run log-only verifier (launch must already be running)
bash install/psycho_nav/share/psycho_nav/scripts/verify_nav2_bringup.sh
```

Goal acceptance test (run after launch):

```bash
ros2 run psycho_nav nav2_goal_acceptance_test --frame map --x 0.0 --y 0.0 --yaw 0.0
```
