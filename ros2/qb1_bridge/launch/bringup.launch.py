"""Robot bridge, robot description and (optionally) Nav2.

    ros2 launch qb1_bridge bringup.launch.py urdf:=/path/to/point_foot.urdf nav2:=true

Generate the URDF with ``qb1-build-description --variant=point_foot --output_dir=...``. Localisation
(map -> odom) and the /points cloud come from an external SLAM / lidar driver.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("qb1_bridge")
    urdf = LaunchConfiguration("urdf")
    return LaunchDescription(
        [
            DeclareLaunchArgument("urdf", description="Path to the robot URDF"),
            DeclareLaunchArgument(
                "bridge_params", default_value=os.path.join(share, "config", "bridge.yaml")
            ),
            DeclareLaunchArgument("nav2", default_value="false"),
            DeclareLaunchArgument(
                "nav2_params", default_value=os.path.join(share, "config", "nav2_params.yaml")
            ),
            Node(
                package="qb1_bridge",
                executable="bridge",
                name="qb1_bridge",
                parameters=[LaunchConfiguration("bridge_params")],
                output="screen",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": ParameterValue(Command(["cat ", urdf]), value_type=str)}],
            ),
            # The generated URDF's root link is "base"; Nav2 and the bridge use "base_link".
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                arguments=["--frame-id", "base_link", "--child-frame-id", "base"],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("nav2_bringup"), "launch", "navigation_launch.py"
                    )
                ),
                launch_arguments={"params_file": LaunchConfiguration("nav2_params")}.items(),
                condition=IfCondition(LaunchConfiguration("nav2")),
            ),
        ]
    )
