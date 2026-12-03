# Hardware validation checklist

The robot model and interfaces were written from public documentation and headers, without access to
the robot. Check the items below on hardware before trusting simulation results or running learned
policies on it.

## Joint ordering

| Interface | Documented leg order | Handled in |
|---|---|---|
| High-level JSON state (`leg_joint_info`) | FL, FR, RL, RR | `robots/quadruped/protocol.py` (no reordering) |
| Low-level shared memory | FR, FL, RR, RL | `robots/quadruped/lowlevel.py` (`_SHM_TO_CANONICAL`) |
| qb1 (canonical) | FL, FR, RL, RR | `description.LEGS` |

The two sources disagree. Lift the robot, move one joint at a time and check which canonical index
changes in `Quadruped.get_observation()` and `LowLevelInterface.read()`. Also check the sign
conventions of abduction, hip and knee against the URDF axes (`qb1-build-description`).

## Message keys

The JSON key names in `protocol.decode` are assumptions. The decoder ignores keys it does not know.
Record a few seconds of traffic (`tcpdump -i <iface> -w state.pcap udp port 8080`) and compare the
payloads with `protocol.py`. Fix the keys there; the rest of the stack uses `RobotState`.

## Dynamics

- **Masses and inertias** (`description/params/*.yaml`) are nominal. Weigh the base and the legs. Treat
  link inertias as estimates until identified, for example by fitting joint torques on excitation
  trajectories.
- **Torque limits**: the public documents give two motor peak torques (28 N·m and 48 N·m). The
  description uses 28 N·m. Measure the limit before raising `effort` in the YAML, because it bounds the
  actions the policies learn.
- **Wheel radius** (wheel-leg variant): 0.09 m is a placeholder.
- **Motor model**: simulation uses ideal PD actuators with armature. Measure joint friction, damping and
  the latency between command and torque, then randomise around them during training.

## Speed scaling

`ClientConfig.max_forward_speed`, `max_lateral_speed` and `max_yaw_rate` convert m/s and rad/s to
normalised joystick values. Calibrate them with the robot's motion-capture or odometry velocity at full
deflection, for each speed level.

## Camera

`description/params/*.yaml: camera` sets the front camera pose and vertical field of view used for
rendering and depth back-projection. Calibrate the intrinsics, then measure the extrinsics relative to
the base frame.
