from collections import defaultdict
import os

from setuptools import setup

package_name = 'psycho_nav'


def collect_data_files(base_dir: str):
    data = defaultdict(list)
    if not os.path.isdir(base_dir):
        return []
    for root, _, files in os.walk(base_dir):
        for filename in files:
            file_path = os.path.join(root, filename)
            install_path = os.path.join('share', package_name, root)
            data[install_path].append(file_path)
    return list(data.items())


data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (
        'share/' + package_name + '/config',
        [
            'config/crowd.yaml',
            'config/crowd_obstacles.yaml',
            'config/persona.yaml',
            'config/mpc.yaml',
            'config/nav2_params.yaml',
            'config/nav2_params_dwb.yaml',
            'config/slam_params.yaml',
            'config/psychology_env.yaml',
            'config/goal_sets.yaml',
        ],
    ),
    ('share/' + package_name + '/description', ['description/limo.urdf.xacro']),
    (
        'share/' + package_name + '/launch',
        [
            'launch/gazebo_nav2.launch.py',
            'launch/psychological_mpc.launch.py',
        ],
    ),
    ('share/' + package_name + '/worlds', ['worlds/tourist_square.world']),
    (
        'share/' + package_name + '/behavior_trees',
        [
            'behavior_trees/navigate_through_poses_no_recovery.xml',
            'behavior_trees/navigate_to_pose_no_recovery.xml',
        ],
    ),
    ('share/' + package_name + '/scripts', ['scripts/verify_nav2_bringup.sh']),
    ('share/' + package_name + '/tools', ['tools/wait_for_tf.py']),
]
data_files += collect_data_files('description/limo_description')
data_files += collect_data_files('models')

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=False,
    author='Maintainer',
    author_email='maintainer@example.com',
    maintainer='Maintainer',
    maintainer_email='maintainer@example.com',
    keywords=['ROS2', 'Nav2', 'MPC', 'Agilex LIMO', 'psychology'],
    description='Psychology-aware MPC navigation stack for dense tourist areas.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'psychology_model = psycho_nav.psychology_model:main',
            'crowd_simulator = psycho_nav.crowd_simulator:main',
            'crowd_obstacle_publisher = psycho_nav.crowd_obstacle_publisher:main',
            'cmd_vel_mux = psycho_nav.cmd_vel_mux:main',
            'high_level_planner = psycho_nav.high_level_planner:main',
            'low_level_mpc = psycho_nav.low_level_mpc:main',
            'slam_nav_bridge = psycho_nav.slam_nav_bridge:main',
            'mpc_visualizer = psycho_nav.visualization:main',
            'mpc_telemetry_recorder = psycho_nav.telemetry_recorder:main',
            'nav2_goal_acceptance_test = psycho_nav.goal_acceptance_test:main',
            'nav2_goal_sweep_test = psycho_nav.goal_sweep_test:main',
            'crowd_camera_overlay = psycho_nav.crowd_camera_overlay:main',
            'spawn_robot = psycho_nav.spawn_robot:main',
            'scan_filter = psycho_nav.scan_filter:main',
        ],
    },
)
