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

See the launch file for arguments to switch personas, enable real hardware, or
adjust SLAM parameters.
