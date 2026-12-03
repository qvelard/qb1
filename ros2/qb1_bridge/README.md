# qb1_bridge

ROS 2 (Jazzy) package connecting Nav2 to the robot's high-level UDP interface through
`qb1.robots.quadruped.HighLevelClient`.

| Interface | Type | Direction |
|---|---|---|
| `cmd_vel` | `geometry_msgs/Twist` | in: body velocity set-point, zeroed after `cmd_vel_timeout_s` |
| `odom` | `nav_msgs/Odometry` | out: robot-reported pose and body velocity |
| `imu` | `sensor_msgs/Imu` | out |
| `odom -> base_link` | TF | out, unless `publish_odom_tf: false` |
| `stand_up`, `sit_down`, `emergency_stop` | `std_srvs/Trigger` | services |

## Build

```bash
pip install -e <repo root>          # into the Python environment ROS 2 uses
colcon build --packages-select qb1_bridge --base-paths ros2
source install/setup.bash
qb1-build-description --variant=point_foot --output_dir=/tmp/qb1_description
ros2 launch qb1_bridge bringup.launch.py urdf:=/tmp/qb1_description/point_foot.urdf nav2:=true
```

## Localisation and perception

Not part of this package. Nav2 needs `map -> odom` and a point cloud on `/points` (or adapt the
observation sources in `config/nav2_params.yaml`). Tested-in-the-field options:

- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (GPL-2.0) or [KISS-ICP](https://github.com/PRBonn/kiss-icp)
  (MIT) for lidar(-inertial) odometry; set `publish_odom_tf: false` when they publish `odom -> base_link`;
- [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox) or a 3D map with a relocaliser for `map -> odom`.

Run them as separate packages: keeping GPL code out of this repository keeps its Apache-2.0 licence intact.

`config/nav2_params.yaml` is derived from Nav2's default parameters; the header lists the changes.
