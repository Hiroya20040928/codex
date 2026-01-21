import os

import launch.logging as launch_logging
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import FindExecutable
from launch.event_handlers import OnProcessExit
from nav2_common.launch import RewrittenYaml


def _guard_gazebo_port(context, *_args, **_kwargs):
    port_value = context.perform_substitution(LaunchConfiguration('gazebo_master_port'))
    port = int(port_value)

    def _port_in_use(table_path: str) -> bool:
        try:
            with open(table_path, encoding='utf-8') as table:
                next(table)
                for line in table:
                    columns = line.split()
                    if len(columns) < 4:
                        continue
                    state = columns[3]
                    # Only block if something is actually listening on the port.
                    if state != '0A':
                        continue
                    local_address = columns[1]
                    _, hex_port = local_address.split(':')
                    if int(hex_port, 16) == port:
                        return True
        except FileNotFoundError:
            return False
        return False

    if _port_in_use('/proc/net/tcp') or _port_in_use('/proc/net/tcp6'):
        raise RuntimeError(
            f'Gazebo master port {port} is already in use. '
            'Stop lingering gzserver/gzclient processes before launching.'
        )

def _log_bt_paths(context, nav_to_pose, nav_through, *_args, **_kwargs):
    logger = launch_logging.get_logger('launch')
    to_pose_path = context.perform_substitution(nav_to_pose)
    through_path = context.perform_substitution(nav_through)
    logger.info(f'Using default_nav_to_pose_bt_xml: {to_pose_path}')
    logger.info(f'Using default_nav_through_poses_bt_xml: {through_path}')


def generate_launch_description():
    psycho_nav_share_path = get_package_share_directory('psycho_nav')
    gazebo_models_path = os.path.join(psycho_nav_share_path, 'models')
    existing_model_path = os.environ.get('GAZEBO_MODEL_PATH', '')
    combined_model_path = (
        f'{gazebo_models_path}:{existing_model_path}'
        if existing_model_path
        else gazebo_models_path
    )

    use_sim_time = LaunchConfiguration('use_sim_time')
    nav2_params_file = LaunchConfiguration('params_file')
    slam_params_file = LaunchConfiguration('slam_params_file')
    world = LaunchConfiguration('world')
    robot_model = LaunchConfiguration('robot_model')
    robot_name = LaunchConfiguration('robot_name')
    nav2_namespace = LaunchConfiguration('nav2_namespace')
    autostart = LaunchConfiguration('autostart')
    gazebo_gui = LaunchConfiguration('gazebo_gui')
    enable_crowd = LaunchConfiguration('enable_crowd')
    crowd_params_file = LaunchConfiguration('crowd_params_file')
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
    world_path = PathJoinSubstitution([psycho_nav_share, 'worlds', world])
    robot_model_path = PathJoinSubstitution([psycho_nav_share, 'description', robot_model])

    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gzserver.launch.py'])
        ]),
        launch_arguments={
            'world': world_path,
            'extra_gazebo_args': '',
        }.items(),
    )
    gazebo_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'), 'launch', 'gzclient.launch.py'])
        ]),
        condition=IfCondition(gazebo_gui),
    )

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'),
            ' ',
            robot_model_path,
        ]),
        value_type=str,
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'robot_description': robot_description,
        }],
    )

    scan_filter = Node(
        package='psycho_nav',
        executable='scan_filter',
        name='scan_filter',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'input_topic': '/scan',
            'output_topic': '/scan_filtered',
            'min_range': 0.35,
            'max_range': 8.0,
            'log_interval': 2.0,
        }],
    )

    cmd_vel_mux = Node(
        package='psycho_nav',
        executable='cmd_vel_mux',
        name='cmd_vel_mux',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'nav2_cmd_vel_topic': '/cmd_vel',
            'mpc_cmd_vel_topic': '/cmd_vel_mpc',
            'output_cmd_vel_topic': '/cmd_vel_mux',
            'mode': 'nav2',
        }],
    )

    spawn_entity = Node(
        package='psycho_nav',
        executable='spawn_robot',
        name='spawn_limo',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'robot_name': robot_name,
            'robot_namespace': nav2_namespace,
            'reference_frame': '',
            'x': 0.0,
            'y': 0.0,
            'z': 0.05,
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
            'spawn_timeout': 60.0,
        }],
    )

    log_slam_params = LogInfo(msg=[
        'Launching slam_toolbox (sync_slam_toolbox_node) with params: ',
        slam_params_file,
    ])

    crowd = Node(
        package='psycho_nav',
        executable='crowd_simulator',
        name='crowd_simulator',
        output='screen',
        parameters=[crowd_params_file, {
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
        condition=IfCondition(enable_crowd),
    )

    slam_node = Node(
        package='slam_toolbox',
        executable='sync_slam_toolbox_node',
        name='sync_slam_toolbox_node',
        output='screen',
        parameters=[slam_params_file],
        arguments=['--ros-args', '--log-level', 'info'],
    )

    nav2_bt_to_pose = PathJoinSubstitution([
        psycho_nav_share,
        'behavior_trees',
        'navigate_to_pose_no_recovery.xml',
    ])
    nav2_bt_through = PathJoinSubstitution([
        psycho_nav_share,
        'behavior_trees',
        'navigate_through_poses_no_recovery.xml',
    ])
    nav2_rewritten_params = RewrittenYaml(
        source_file=nav2_params_file,
        root_key='',
        convert_types=True,
        param_rewrites={
            'bt_navigator.ros__parameters.default_nav_to_pose_bt_xml': nav2_bt_to_pose,
            'bt_navigator.ros__parameters.default_nav_through_poses_bt_xml': nav2_bt_through,
        },
    )

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('nav2_bringup'), 'launch', 'navigation_launch.py'])
        ]),
        launch_arguments={
            'namespace': nav2_namespace,
            'use_sim_time': use_sim_time,
            'params_file': nav2_rewritten_params,
            'autostart': autostart,
        }.items(),
    )
    tf_wait_timeout = LaunchConfiguration('tf_wait_timeout')
    wait_for_map_tf = ExecuteProcess(
        cmd=[
            FindExecutable(name='python3'),
            PathJoinSubstitution([psycho_nav_share, 'tools', 'wait_for_tf.py']),
            '--from-frame',
            'map',
            '--to-frame',
            'odom',
            '--timeout',
            tf_wait_timeout,
        ],
        name='wait_for_map_tf',
        output='screen',
    )

    nav2_after_map = RegisterEventHandler(
        OnProcessExit(
            target_action=wait_for_map_tf,
            on_exit=[nav2_launch],
        )
    )
    log_bt_paths = OpaqueFunction(
        function=_log_bt_paths,
        kwargs={
            'nav_to_pose': nav2_bt_to_pose,
            'nav_through': nav2_bt_through,
        },
    )

    return LaunchDescription([
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', combined_model_path),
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
        DeclareLaunchArgument('enable_crowd', default_value='true'),
        DeclareLaunchArgument('crowd_params_file', default_value=PathJoinSubstitution([
            psycho_nav_share, 'config', 'crowd.yaml'
        ])),
        DeclareLaunchArgument('crowd_model_style', default_value='cylinder'),
        DeclareLaunchArgument('crowd_model_uri', default_value='model://walking_person'),
        DeclareLaunchArgument('enable_followers', default_value='false'),
        DeclareLaunchArgument('followers_count', default_value='1'),
        DeclareLaunchArgument('follower_distance', default_value='1.4'),
        DeclareLaunchArgument('follower_lateral', default_value='0.6'),
        DeclareLaunchArgument('follower_speed', default_value='1.0'),
        DeclareLaunchArgument('follower_height', default_value='1.7'),
        DeclareLaunchArgument('enable_follower_camera', default_value='false'),
        DeclareLaunchArgument('gazebo_master_port', default_value='11345'),
        DeclareLaunchArgument('tf_wait_timeout', default_value='60.0'),
        OpaqueFunction(function=_guard_gazebo_port),
        SetEnvironmentVariable(
            'GAZEBO_MASTER_URI',
            PythonExpression([
                "'http://localhost:' + str(",
                LaunchConfiguration('gazebo_master_port'),
                ')',
            ]),
        ),
        gazebo_server,
        gazebo_client,
        robot_state_publisher,
        scan_filter,
        cmd_vel_mux,
        TimerAction(period=6.0, actions=[spawn_entity]),
        crowd,
        log_slam_params,
        slam_node,
        log_bt_paths,
        wait_for_map_tf,
        nav2_after_map,
    ])
