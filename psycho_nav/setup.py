from setuptools import setup

package_name = 'psycho_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/persona.yaml', 'config/mpc.yaml']),
        ('share/' + package_name + '/launch', ['launch/gazebo_nav2.launch.py']),
        ('share/' + package_name + '/worlds', ['worlds/tourist_square.world']),
    ],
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
            'high_level_planner = psycho_nav.high_level_planner:main',
            'low_level_mpc = psycho_nav.low_level_mpc:main',
            'slam_nav_bridge = psycho_nav.slam_nav_bridge:main',
            'mpc_visualizer = psycho_nav.visualization:main',
        ],
    },
)
