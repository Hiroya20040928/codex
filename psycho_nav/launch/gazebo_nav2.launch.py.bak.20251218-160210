from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    persona = LaunchConfiguration('persona')
    persona_file = LaunchConfiguration('persona_file')
    use_sim_time = LaunchConfiguration('use_sim_time')
    params_file = LaunchConfiguration('params_file')
    slam_params_file = LaunchConfiguration('slam_params_file')

    # SLAM (slam_toolbox) bringup
    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            get_package_share_directory('nav2_bringup'), '/launch/slam_launch.py'
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': slam_params_file,
        }.items(),
    )

    # Nav2 navigation bringup
    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            get_package_share_directory('nav2_bringup'), '/launch/navigation_launch.py'
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': params_file,
            'autostart': 'true',
        }.items(),
    )

    long_planner = Node(
        package='psycho_nav',
        executable='high_level_planner',
        name='long_horizon_planner',
        output='screen',
        parameters=[{
            'persona': persona,
            'persona_file': persona_file,
            'use_sim_time': use_sim_time
        }],
    )

    bridge = Node(
        package='psycho_nav',
        executable='slam_nav_bridge',
        name='slam_nav_bridge',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    mpc = Node(
        package='psycho_nav',
        executable='low_level_mpc',
        name='short_horizon_mpc',
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time},
            get_package_share_directory('psycho_nav') + '/config/mpc.yaml',
        ],
    )

    visual = Node(
        package='psycho_nav',
        executable='mpc_visualizer',
        name='mpc_visualizer',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('persona', default_value='default'),
        DeclareLaunchArgument(
            'persona_file',
            default_value=get_package_share_directory('psycho_nav') + '/config/persona.yaml'
        ),
        DeclareLaunchArgument('use_sim_time', default_value='true'),

        # Nav2 / SLAM parameter files
        DeclareLaunchArgument(
            'params_file',
            default_value='/opt/ros/humble/share/nav2_bringup/params/nav2_multirobot_params_1.yaml'
        ),
        DeclareLaunchArgument(
            'slam_params_file',
            default_value='/opt/ros/humble/share/nav2_bringup/params/nav2_multirobot_params_1.yaml'
        ),

        slam_launch,
              nav_launch,
        nav2_launch,
        long_planner,
        bridge,
        mpc,
        visual,
    ])
