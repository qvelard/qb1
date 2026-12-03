# Safety

`qb1` produces commands for a real legged robot. **A quadruped can fall, kick, pinch and crush.** Its legs
move fast and with high torque. Read this document fully before you connect `qb1` to the robot.

## The operator is responsible

**The software is provided as-is.** You are physically responsible for every run on hardware. The safety
features in `qb1` reduce risk; they do not remove it, and they do not replace an operator who watches the
robot with an emergency stop in hand.

## The emergency stop is always authoritative

- Keep the robot's own emergency stop (remote or physical) **within reach** for every run. It must work
  whatever `qb1` is doing.
- `qb1` never disables the robot's own protections. Its stop and damping paths are a second line of
  defence, not the first.
- If the link to the robot drops, assume the last command may still be executing until you see the robot
  stop.

## Simulation-first

- Run every policy and every configuration change in simulation first: MuJoCo (`qb1-play-locomotion`,
  `qb1-plan-wm`, `qb1-vln`) and, for locomotion, Isaac Lab.
- Check the items in [docs/source/hardware.mdx](docs/source/hardware.mdx) (joint order and signs, message
  keys, torque limits) before trusting any transfer to hardware.

## Staged bring-up

Move to the next stage only after the previous one behaves as expected. Stop at the first anomaly.

1. **Robot powered, motors passive.** Read state only; check rates and values.
2. **Robot on a stand** (feet off the ground). Send small commands; watch joint motion and signs.
3. **Robot on a gantry or harness**, able to touch the ground without falling.
4. **Floor, open area, low speed** (≤ 0.3 m/s, ≤ 0.5 rad/s), people at a safe distance.
5. Raise limits gradually.

## Checklist before every run

- [ ] Emergency stop tested and within reach.
- [ ] Clear area, no people or pets inside the robot's reach; observers briefed.
- [ ] Speed limits (`ClientConfig.max_forward_speed`, `max_lateral_speed`, `max_yaw_rate`) set
      conservatively.
- [ ] Battery charged and seated.
- [ ] `qb1-hil-check` reports GO for the link in use (Ethernet or Wi-Fi) before walking.
- [ ] After any change to joint-level code: the stand test again, before the floor.
- [ ] Onboard policy: vendor controller stopped, `--dry_run=true` on a stand checked joint by joint
      (index, sign, offset) before the first write.

## What `qb1` does and does not enforce

`qb1` **does**:
- clip body-twist commands to the configured speed limits, and send a zero command before it disconnects;
- in the onboard locomotion runner (`qb1-deploy-locomotion`):
  - switch to joint damping on a hardware fault (base tilt, joint beyond its limits, stale IMU, missed
    1 kHz writes, non-finite policy output) and stay there until the operator asks for passive;
  - stop in place, standing, when the PC's commands stop arriving.

`qb1` **does not**: replace the robot's own controller protections, detect obstacles on its own outside
the navigation stacks, or guarantee that a learned policy is stable on hardware.

## Reporting a safety issue

Report safety-relevant bugs (a path that can send an unsafe command, a clamp that fails, a stop that does
not fire) privately through GitHub's security advisories on the repository. Do not run a build with a
known safety defect on hardware.
