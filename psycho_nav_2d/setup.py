from setuptools import setup

package_name = 'psycho_nav_2d'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', [
            'config/world_2d.yaml',
            'config/world_2d_mpc.yaml',
            'config/world_2d_corridor.yaml',
            'config/world_2d_crosswalk.yaml',
            'config/world_2d_merge.yaml',
            'config/world_2d_pylons.yaml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='Maintainer',
    maintainer_email='maintainer@example.com',
    description='2D GUI simulator for psychology-aware hierarchical MPC.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'psycho_nav_2d_sim = psycho_nav_2d.sim_app:main',
            'psycho_nav_2d_mpc = psycho_nav_2d.sim_app_mpc:main',
        ],
    },
)
