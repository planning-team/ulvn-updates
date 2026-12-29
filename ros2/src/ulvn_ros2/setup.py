from glob import glob
import os
from setuptools import find_packages, setup

package_name = "ulvn_ros2"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ULVN Authors",
    maintainer_email="ulvn@example.com",
    description="ROS 2 topological graph localization and planning (BPL & BASS).",
    license="MIT",
    entry_points={
        "console_scripts": [
            "ulvn_planner = ulvn_ros2.planner_node:main",
            "ulvn_local_planner = ulvn_ros2.local_planner_node:main",
            "ulvn_flownav_planner = ulvn_ros2.flownav_planner_node:main",
            "ulvn_logonav_planner = ulvn_ros2.logonav_planner_node:main",
            "ulvn_pd_controller = ulvn_ros2.pd_controller_node:main",
            "ulvn_trajectory_controller = ulvn_ros2.trajectory_controller_node:main",
            "ulvn_replay = ulvn_ros2.replay_node:main",
        ],
    },
)
