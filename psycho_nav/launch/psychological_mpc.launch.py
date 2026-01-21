from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    persona = LaunchConfiguration('persona')
    persona_file = LaunchConfiguration('persona_file')
    nav2_params_file = LaunchConfiguration('params_file')
    slam_params_file = LaunchConfiguration('slam_params_file')
    psychology_env_file = LaunchConfiguration('psychology_env_file')
    world = LaunchConfiguration('world')
    robot_model = LaunchConfiguration('robot_model')
    robot_name = LaunchConfiguration('robot_name')
    nav2_namespace = LaunchConfiguration('nav2_namespace')
    autostart = LaunchConfiguration('autostart')
    gazebo_gui = LaunchConfiguration('gazebo_gui')
    gazebo_master_port = LaunchConfiguration('gazebo_master_port')
    tf_wait_timeout = LaunchConfiguration('tf_wait_timeout')
    mpc_cmd_vel_topic = LaunchConfiguration('mpc_cmd_vel_topic')
    cmd_vel_mode = LaunchConfiguration('cmd_vel_mode')
    enable_telemetry = LaunchConfiguration('enable_telemetry')
    telemetry_rate = LaunchConfiguration('telemetry_rate')
    telemetry_log_dir = LaunchConfiguration('telemetry_log_dir')
    telemetry_console_rate = LaunchConfiguration('telemetry_console_rate')
    enable_camera_overlay = LaunchConfiguration('enable_camera_overlay')
    camera_frame = LaunchConfiguration('camera_frame')
    camera_image_topic = LaunchConfiguration('camera_image_topic')
    camera_info_topic = LaunchConfiguration('camera_info_topic')
    model_frame = LaunchConfiguration('model_frame')
    crowd_model_style = LaunchConfiguration('crowd_model_style')
    crowd_model_uri = LaunchConfiguration('crowd_model_uri')
    enable_followers = LaunchConfiguration('enable_followers')
    followers_count = LaunchConfiguration('followers_count')
    follower_distance = LaunchConfiguration('follower_distance')
    follower_lateral = LaunchConfiguration('follower_lateral')
    follower_speed = LaunchConfiguration('follower_speed')
    follower_height = LaunchConfiguration('follower_height')
    enable_follower_camera = LaunchConfiguration('enable_follower_camera')

    psycho_nav_share = FindPackageShare('psycho_nav')
    persona_default = PathJoinSubstitution([psycho_nav_share, 'config', 'persona.yaml'])
    mpc_params = PathJoinSubstitution([psycho_nav_share, 'config', 'mpc.yaml'])
    crowd_params = PathJoinSubstitution([psycho_nav_share, 'config', 'crowd.yaml'])
    crowd_obstacle_params = PathJoinSubstitution([psycho_nav_share, 'config', 'crowd_obstacles.yaml'])
    psychology_env_default = PathJoinSubstitution([psycho_nav_share, 'config', 'psychology_env.yaml'])

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([psycho_nav_share, 'launch', 'gazebo_nav2.launch.py'])
        ]),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': nav2_params_file,
            'slam_params_file': slam_params_file,
            'world': world,
            'robot_model': robot_model,
            'robot_name': robot_name,
            'nav2_namespace': nav2_namespace,
            'autostart': autostart,
            'gazebo_gui': gazebo_gui,
            'gazebo_master_port': gazebo_master_port,
            'tf_wait_timeout': tf_wait_timeout,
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
            'psychology_env_file': psychology_env_file,
            'use_sim_time': use_sim_time,
            'plan_topic': '/plan',
            'follower_pose_topic': '/follower_pose',
        }],
    )


    mpc = Node(
        package='psycho_nav',
        executable='low_level_mpc',
        name='short_horizon_mpc',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'cmd_vel_topic': mpc_cmd_vel_topic,
            'persona': persona,
            'persona_file': persona_file,
            'psychology_env_file': psychology_env_file,
            'model_states_topic': '/gazebo/model_states',
            'fallback_model_states_topic': '/model_states',
            'pedestrian_prefix': 'pedestrian',
            'follower_pose_topic': '/follower_pose',
        }, mpc_params],
    )

    cmd_vel_mux = Node(
        package='psycho_nav',
        executable='cmd_vel_mux',
        name='cmd_vel_mux',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'nav2_cmd_vel_topic': '/cmd_vel',
            'mpc_cmd_vel_topic': mpc_cmd_vel_topic,
            'output_cmd_vel_topic': '/cmd_vel_mux',
            'mode': cmd_vel_mode,
            'auto_timeout': 0.5,
        }],
    )

    visual = Node(
        package='psycho_nav',
        executable='mpc_visualizer',
        name='mpc_visualizer',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    telemetry = Node(
        package='psycho_nav',
        executable='mpc_telemetry_recorder',
        name='mpc_telemetry_recorder',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'log_dir': telemetry_log_dir,
            'sample_rate': telemetry_rate,
            'cmd_topic': '/cmd_vel_mux',
            'plan_topic': 'psycho_nav/biased_path',
            'model_states_topic': '/gazebo/model_states',
            'fallback_model_states_topic': '/model_states',
            'pedestrian_prefix': 'pedestrian',
            'console_rate': telemetry_console_rate,
        }],
        condition=IfCondition(enable_telemetry),
    )

    crowd = Node(
        package='psycho_nav',
        executable='crowd_simulator',
        name='crowd_simulator',
        output='screen',
        parameters=[crowd_params, {
            'use_sim_time': use_sim_time,
            'model_style': crowd_model_style,
            'model_uri': crowd_model_uri,
            'enable_followers': enable_followers,
            'followers_count': followers_count,
            'follower_distance': follower_distance,
            'follower_lateral': follower_lateral,
            'follower_speed': follower_speed,
            'follower_height': follower_height,
            'enable_follower_camera': enable_follower_camera,
        }],
    )

    crowd_obstacles = Node(
        package='psycho_nav',
        executable='crowd_obstacle_publisher',
        name='crowd_obstacle_publisher',
        output='screen',
        parameters=[crowd_obstacle_params, {
            'use_sim_time': use_sim_time,
            'robot_model_name': robot_name,
        }],
    )

    camera_overlay = Node(
        package='psycho_nav',
        executable='crowd_camera_overlay',
        name='crowd_camera_overlay',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'image_topic': camera_image_topic,
            'camera_info_topic': camera_info_topic,
            'model_states_topic': '/gazebo/model_states',
            'fallback_model_states_topic': '/model_states',
            'model_frame': model_frame,
            'camera_frame': camera_frame,
            'pedestrian_prefix': 'pedestrian',
            'follower_prefix': 'follower',
        }],
        condition=IfCondition(enable_camera_overlay),
    )

    return LaunchDescription([
        DeclareLaunchArgument('persona', default_value='default'),
        DeclareLaunchArgument('persona_file', default_value=persona_default),
        DeclareLaunchArgument('psychology_env_file', default_value=psychology_env_default),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('params_file', default_value=PathJoinSubstitution([
            psycho_nav_share, 'config', 'nav2_params.yaml'
        ])),
        DeclareLaunchArgument('slam_params_file', default_value=PathJoinSubstitution([
            psycho_nav_share, 'config', 'slam_params.yaml'
        ])),
        DeclareLaunchArgument('world', default_value='tourist_square.world'),
        DeclareLaunchArgument('robot_model', default_value='limo_description/urdf/limo_four_diff.xacro'),
        DeclareLaunchArgument('robot_name', default_value='psycho_limo'),
        DeclareLaunchArgument('nav2_namespace', default_value=''),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('gazebo_gui', default_value='true'),
        DeclareLaunchArgument('gazebo_master_port', default_value='11345'),
        DeclareLaunchArgument('tf_wait_timeout', default_value='60.0'),
        DeclareLaunchArgument('mpc_cmd_vel_topic', default_value='cmd_vel_mpc'),
        DeclareLaunchArgument('cmd_vel_mode', default_value='auto'),
        DeclareLaunchArgument('enable_telemetry', default_value='true'),
        DeclareLaunchArgument('telemetry_rate', default_value='2.0'),
        DeclareLaunchArgument('telemetry_log_dir', default_value='log/telemetry'),
        DeclareLaunchArgument('telemetry_console_rate', default_value='1.0'),
        DeclareLaunchArgument('enable_camera_overlay', default_value='true'),
        DeclareLaunchArgument('camera_frame', default_value='camera_optical_link'),
        DeclareLaunchArgument('camera_image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera_info'),
        DeclareLaunchArgument('model_frame', default_value='odom'),
        DeclareLaunchArgument('crowd_model_style', default_value='cylinder'),
        DeclareLaunchArgument('crowd_model_uri', default_value='model://walking_person'),
        DeclareLaunchArgument('enable_followers', default_value='false'),
        DeclareLaunchArgument('followers_count', default_value='1'),
        DeclareLaunchArgument('follower_distance', default_value='1.4'),
        DeclareLaunchArgument('follower_lateral', default_value='0.6'),
        DeclareLaunchArgument('follower_speed', default_value='1.0'),
        DeclareLaunchArgument('follower_height', default_value='1.7'),
        DeclareLaunchArgument('enable_follower_camera', default_value='false'),
        nav2_launch,
        crowd,
        crowd_obstacles,
        long_planner,
        mpc,
        cmd_vel_mux,
        telemetry,
        visual,
        camera_overlay,
    ])
