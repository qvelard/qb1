<p align="center">
  <img src="media/readme/banner.png" alt="Stalium AI" width="100%" />
</p>

# qb1

[![CI](https://github.com/qvelard/qb1/actions/workflows/ci.yml/badge.svg)](https://github.com/qvelard/qb1/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-qb1%20License%201.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](pyproject.toml)
[![Status](https://img.shields.io/badge/status-pre--alpha-orange.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-stalium-yellow.svg)](https://huggingface.co/stalium)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

**Learning-based locomotion, navigation and world models for a small quadruped.** `qb1` covers the
**robot model → simulation → learning → evaluation → deployment** loop for two variants of the same
robot: **point-foot** (12 actuated joints) and **wheel-leg** (16, one wheel per leg). Everything runs on
open-source simulators (MuJoCo, Isaac Lab).

⚠️ **Legged robots are dangerous.** Read [SAFETY.md](SAFETY.md) before running anything on hardware.
`qb1` is simulation-first by design and by default.

## What this is / what this is not

**This is:**

- One installable package (`src/qb1`) laid out after [LeRobot](https://github.com/huggingface/lerobot):
  abstract robot interfaces, dataclass configs and command-line entry points configured with
  [draccus](https://github.com/dlwh/draccus).
- A parametric robot description that generates MJCF and URDF for both variants.
- Three learning stacks on top of a shared navigation interface:
  - velocity-tracking **locomotion** with PPO, in MuJoCo and Isaac Lab;
  - **zero-shot visual-language navigation** (VLN) with a scene graph and a language model;
  - **latent world models** (JEPA) with model-predictive planning.
- A robot interface for the real platform (high-level UDP, low-level shared memory) and a ROS 2 / Nav2
  bridge.

**This is not:**

- ❌ A fork of LeRobot. We follow its design, and depend on it only for the `LeRobotDataset` format.
- ❌ Firmware. The motor drivers and the robot's own controller stay in charge of the hardware.
- ❌ Validated on hardware yet. Every hardware assumption is listed in
  [docs/source/hardware.mdx](docs/source/hardware.mdx).

## Quick Start

Requires Python ≥ 3.10 (Isaac Lab needs 3.11). The `hub` extra (LeRobotDataset) needs Python ≥ 3.12.

```bash
git clone https://github.com/qvelard/qb1.git
cd qb1
uv venv -p 3.12 && source .venv/bin/activate
uv pip install -e ".[locomotion,vln,wm,hub,dev]"   # extras: mujoco, locomotion, vln, detection, wm, hub, dev
```

For headless rendering, use EGL on a GPU machine or OSMesa (`apt install libosmesa6`), and export
`MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

The whole pipeline runs on a laptop CPU with small settings:

```bash
# 1. Generate the robot model (MJCF + URDF).
qb1-build-description --variant=point_foot --output_dir=out/description

# 2. Train a walking policy in MuJoCo and export it to ONNX.
qb1-train-locomotion --env.variant=point_foot --env.num_envs=64 --ppo.max_iterations=1500
qb1-play-locomotion --policy=outputs/locomotion/point_foot/policy.onnx --viewer=true

# 3. Record navigation episodes, publish them, train a world model, plan to goal images.
hf auth login
export HF_ORG=stalium        # the Stalium AI organisation on the Hugging Face Hub
qb1-record --output=data/nav.h5 --num_scenes=20 --episodes_per_scene=10 \
           --push_to_hub=true --repo_id=${HF_ORG}/qb1_mujoco_nav_random      # private by default
qb1-train-wm --dataset=${HF_ORG}/qb1_mujoco_nav_random --output_dir=outputs/wm  # or a local .h5
qb1-plan-wm --checkpoint=outputs/wm/last.pt --planner.solver=cem

# 4. Zero-shot object-goal navigation (oracle detector, no language model).
qb1-vln --num_scenes=5 --llm=none
```

See [docs/source/quickstart.mdx](docs/source/quickstart.mdx) for a step-by-step walkthrough.

## Robots & Control

`qb1` implements a LeRobot-style `Robot` interface. The real robot takes **body twists** and returns base
and joint state:

```python
from qb1.robots.quadruped import ClientConfig, Quadruped, QuadrupedConfig

robot = Quadruped(QuadrupedConfig(variant="point_foot", client=ClientConfig(robot_ip="192.168.234.1")))
robot.connect()                                   # waits for state, takes control, stands up
obs = robot.get_observation()                     # base pose and velocities, 16 joint positions and velocities
robot.send_action({"vx": 0.2, "vy": 0.0, "wz": 0.0})   # clipped to the configured speed limits
robot.disconnect()                                # zero command, then closes the link
```

| Layer | Interface | Where it runs | Module |
|---|---|---|---|
| High level | body twist + modes over UDP (JSON) | any machine on the robot's network | `qb1.robots.quadruped.HighLevelClient` |
| Low level | joint PD targets through POSIX shared memory, 1 kHz | the robot's onboard computer | `qb1.robots.quadruped.lowlevel` |
| ROS 2 | `cmd_vel`, `odom`, `imu`, TF; Nav2 configuration | any ROS 2 Jazzy machine | [`ros2/qb1_bridge`](ros2/qb1_bridge/README.md) |
| Simulation | `NavEnv` contract (`reset`, `step(Twist)`) | MuJoCo, kinematic or policy-driven base | `qb1.envs` |

Nominal robot parameters live in `src/qb1/description/params/*.yaml`. Collision geometry is primitive
(boxes, capsules, spheres, cylinders).

## Datasets

Navigation episodes are published on the **Hugging Face Hub** as
[`LeRobotDataset`](https://huggingface.co/docs/lerobot), under the [`stalium`](https://huggingface.co/stalium)
organisation. Locally, `qb1` trains from an HDF5 cache: it is faster than video decoding for random window
sampling, and any Hub dataset is converted to it once.

| Feature | Shape | Content |
|---|---|---|
| `observation.images.front` | (H, W, 3), video | front camera image |
| `observation.state` | (7,) | `[x, y, cos(yaw), sin(yaw), vx, vy, wz]` |
| `action` | (3,) | commanded body twist `[vx, vy, wz]` (m/s, rad/s) |

The order of the vectors is a public contract: see
[docs/source/dataset_schema.mdx](docs/source/dataset_schema.mdx).

⚠️ **Data policy.** Simulation datasets may be public. **Real-robot recordings stay private**: they can
show people, rooms and places. Every `qb1` push is private unless `--private=false` is passed. See
[docs/source/huggingface.mdx](docs/source/huggingface.mdx).

| Dataset | Content | Visibility |
|---|---|---|
| [`stalium/qb1_mujoco_nav_random`](https://huggingface.co/datasets/stalium/qb1_mujoco_nav_random) | 60 episodes × 120 steps at 10 Hz, 64×64 RGB, 10 procedural MuJoCo scenes, smoothed random twists | private (demo) |

## Models

| Category | Method | Training | Status |
|---|---|---|---|
| **Locomotion** | PPO velocity tracking (rsl_rl), exported to ONNX | MuJoCo (CPU) or Isaac Lab (GPU) | sim only |
| **World models** | LeWorldModel: JEPA + SIGReg, from pixels; CEM / gradient planning | `qb1-train-wm` | sim only |
| **Navigation** | UniGoal-style zero-shot agent: occupancy map, scene graph, goal graph, fast marching | none (zero-shot) | sim only |

Published checkpoints (all in the [`qb1` Collection](https://huggingface.co/collections/stalium/qb1-6b11b8eaafe47f238e836781)):

| Model | Content | Visibility |
|---|---|---|
| [`stalium/qb1_wm_conv64_mujoco_nav`](https://huggingface.co/stalium/qb1_wm_conv64_mujoco_nav) | demonstration world model: conv encoder, 64×64, trained on `qb1_mujoco_nav_random`; CEM goal reaching 60 % on 20 episodes | private (demo) |

```bash
qb1-plan-wm --checkpoint=stalium/qb1_wm_conv64_mujoco_nav --planner.solver=cem    # Hub id or local path
qb1-play-locomotion --policy=<org>/<locomotion repo>                              # downloads policy.onnx + .json
qb1-push --kind=world_model --path=outputs/wm/last.pt --repo_id=${HF_ORG}/<name>  # private by default
```

- Locomotion: both backends implement the same observation, action and reward definitions. The exported
  `policy.onnx` + `policy.json` runs in the MuJoCo navigation environment (`--env.mode=policy`) and on the
  robot's joint interface. See [docs/source/locomotion.mdx](docs/source/locomotion.mdx) and
  [isaaclab/README.md](isaaclab/README.md).
- World models: next-embedding prediction plus the SIGReg regulariser, with optional state-probe and
  inverse-dynamics losses. See [docs/source/world_models.mdx](docs/source/world_models.mdx).
- Navigation: the language-model client speaks the OpenAI chat API, so Ollama, vLLM and hosted endpoints
  work interchangeably. See [docs/source/vln.mdx](docs/source/vln.mdx).

## Inference & Evaluation

| Task | Command | Metrics |
|---|---|---|
| Locomotion | `qb1-play-locomotion --policy=<policy.onnx>` | velocity-tracking error, falls |
| World-model planning | `qb1-plan-wm --checkpoint=<last.pt>` | success rate, final distance, random-policy baseline |
| VLN | `qb1-vln --detector=grounded_sam --llm=openai` | success rate, SPL, distance to goal |

Training checkpoints are plain `state_dict`s with their config and normalisation statistics, loaded with
`torch.load(..., weights_only=True)`. Published checkpoints use `safetensors` plus JSON config files.

## Hardware

> 🚧 **Not validated on hardware yet.** The description and interfaces were written from public
> documentation. [docs/source/hardware.mdx](docs/source/hardware.mdx) lists what must be measured on the
> robot (joint order and signs, message keys, masses, torque limits, camera calibration) before trusting
> simulation results.

## Hardware-in-the-loop

Run the planners and agents on a PC while the robot walks, over **wired Ethernet or Wi-Fi**. The PC streams
body twists and reads odometry back; joint control stays on the robot.

```bash
qb1-hil-check --link=wifi                               # RTT, loss, jitter, message rates -> GO / NO-GO
qb1-hil --task=record --env.link=ethernet --repo_id=${HF_ORG}/qb1_real_nav_teleop   # teleop, pushed private
qb1-hil --task=wm_goal --env.link=wifi --checkpoint=stalium/qb1_wm_conv64_mujoco_nav
```

| Link | Robot address | Twist rate | Deadman | Images |
|---|---|---|---|---|
| Ethernet | 192.168.168.168 | 50 Hz | 0.2 s | up to 640 px |
| Wi-Fi (robot is the access point) | 192.168.234.1 | 20 Hz | 0.5 s | 320 px |

See [docs/source/hil.mdx](docs/source/hil.mdx).

**Our locomotion policy on the joints.** The policy runs on the onboard computer, the only machine with
the joint-level shared memory, next to a 1 kHz joint writer; the PC sends twist and mode over the same link.
A link drop stops the robot in place, standing; only a hardware fault (tilt, joint limits, stale IMU,
missed writes) switches to damping.

```bash
qb1-deploy-locomotion --policy=<dir>/policy.onnx --sim=true          # rehearse on a PC (MuJoCo shared memory)
qb1-deploy-locomotion --policy=<dir>/policy.onnx --dry_run=true      # onboard, robot on a stand: no writes
qb1-teleop --target=onboard --link=wifi                              # u stand, p policy, x damping
```

See [docs/source/hil_onboard.mdx](docs/source/hil_onboard.mdx).

## Teleoperation

```bash
qb1-teleop --client.robot_ip=192.168.234.1     # Wi-Fi; 192.168.168.168 over Ethernet
```

Keyboard teleoperation sends body twists through the high-level interface. For Nav2, see
[ros2/qb1_bridge](ros2/qb1_bridge/README.md).

## Safety

The high-level client clips every command to configured speed limits, and the robot interface sends a
zero command on disconnect. The onboard runner damps the joints on any hardware fault and stops in place
when the link drops. **None of this replaces the operator.** Read [SAFETY.md](SAFETY.md).

## Roadmap

- [x] Parametric description (MJCF, URDF) for both variants
- [x] Locomotion: MuJoCo and Isaac Lab tasks, PPO, ONNX export
- [x] Zero-shot VLN agent and benchmark
- [x] JEPA world model, CEM and gradient planners, goal-reaching evaluation
- [x] ROS 2 bridge and Nav2 configuration
- [x] Datasets on the Hugging Face Hub as `LeRobotDataset`
- [x] Models on the Hub (world models, locomotion policies) and a `qb1` Collection
- [ ] A converged locomotion policy published on the Hub
- [x] Hardware-in-the-loop over Ethernet or Wi-Fi, high level: twist from a PC (`qb1-hil`, `qb1-hil-check`)
- [x] Hardware-in-the-loop, low level: our locomotion policy onboard, supervised from the PC
      (`qb1-deploy-locomotion`, rehearsed against a shared-memory simulator)
- [ ] Onboard bring-up on the robot: joint signs and offsets, vendor controller hand-over
- [ ] System identification and sim-to-real transfer

## Resources

- **[LeRobot](https://github.com/huggingface/lerobot):** the design `qb1` follows.
- **[Isaac Lab](https://github.com/isaac-sim/IsaacLab)** and **[MuJoCo](https://github.com/google-deepmind/mujoco):** simulators.
- **[Dataset schema](docs/source/dataset_schema.mdx):** the public observation and action contract.
- **[Hugging Face Hub](docs/source/huggingface.mdx):** data policy, authentication, naming, conversion.
- **[Hardware-in-the-loop](docs/source/hil.mdx):** link profiles, link check, real-robot runs.
- **[Onboard locomotion](docs/source/hil_onboard.mdx):** modes, faults, deadman, bring-up.
- **[Hardware checklist](docs/source/hardware.mdx):** what to measure on the robot.
- **[ROS 2 bridge](ros2/qb1_bridge/README.md):** Nav2 integration.

## Citation

If you use `qb1`, please cite it, and the original works behind the navigation and world-model
components:

```bibtex
@misc{qb12026,
  title  = {qb1: learning-based locomotion, navigation and world models for a small quadruped},
  author = {the qb1 authors},
  year   = {2026},
  url    = {https://github.com/qvelard/qb1}
}
@article{yin2025unigoal,
  title   = {UniGoal: Towards Universal Zero-shot Goal-oriented Navigation},
  author  = {Yin, Hang and Xu, Xiuwei and Zhao, Linqing and Wang, Ziwei and Zhou, Jie and Lu, Jiwen},
  journal = {arXiv preprint arXiv:2503.10630},
  year    = {2025}
}
@article{maes2026lewm,
  title   = {LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author  = {Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Contribute

Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

[qb1 License 1.0](LICENSE): the terms of Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)), free for
individuals, research, teaching and companies up to EUR 1M of yearly revenue. Companies above that
threshold need a commercial licence from Stalium AI. Versions published before this licence stay under
Apache-2.0. `qb1` is developed by Stalium AI. It is not affiliated with or
endorsed by Hugging Face. Adapted third-party code is listed in
[docs/source/third_party.mdx](docs/source/third_party.mdx).
