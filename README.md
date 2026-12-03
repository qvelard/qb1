# qb1

Research code for a small quadruped in two variants, **point-foot** (12 actuated joints) and
**wheel-leg** (16: one wheel per leg). It covers the robot model, the robot interface, locomotion
learning, zero-shot visual-language navigation and latent world models. All of it runs on open-source
simulators (MuJoCo, Isaac Lab).

The layout follows [LeRobot](https://github.com/huggingface/lerobot): one installable package under `src/`,
abstract robot interfaces with dataclass configs, and command-line entry points configured with
[draccus](https://github.com/dlwh/draccus).

```
src/qb1/
├── description/     parametric robot model (YAML) -> MJCF and URDF
├── robots/          Robot ABC; quadruped UDP client, shared-memory joint interface, mock robot
├── sim/             MuJoCo model helpers, procedural indoor scenes
├── locomotion/      velocity-tracking task (MuJoCo, rsl_rl VecEnv), PPO training, ONNX policy runner
├── envs/            navigation environment contract and its MuJoCo implementation
├── vln/             graph-guided zero-shot object/instruction navigation
├── world_models/    JEPA world model, CEM / gradient planners, goal-reaching evaluation
├── datasets/        episode recording and HDF5 storage
└── scripts/         command-line entry points
isaaclab/            Isaac Lab extension: velocity-tracking tasks for both variants
ros2/qb1_bridge/     ROS 2 bridge (cmd_vel, odom, imu, TF) and Nav2 configuration
```

## Installation

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install -e ".[locomotion,vln,wm,dev]"
```

Extras: `mujoco`, `locomotion`, `vln`, `detection` (Grounding DINO + SAM through `transformers`), `wm`,
`dev`. For headless rendering, use EGL on a GPU machine or OSMesa (`apt install libosmesa6`), and export
`MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

## Usage

### Robot model

```bash
qb1-build-description --variant=wheel_leg --output_dir=out/description   # writes .xml (MJCF) and .urdf
```

Nominal parameters live in `src/qb1/description/params/*.yaml`. Collision geometry is primitive (boxes,
capsules, spheres, cylinders). See [docs/hardware.md](docs/hardware.md) for the parameters still to be
identified on the real robot.

### Locomotion

```bash
# MuJoCo, CPU, for development and sim-to-sim checks
qb1-train-locomotion --env.variant=point_foot --env.num_envs=64 --ppo.max_iterations=1500
qb1-play-locomotion --policy=outputs/locomotion/point_foot/policy.onnx --viewer=true

# Isaac Lab, GPU, for training at scale: see isaaclab/README.md
```

Both backends implement the same observation, action and reward definitions. The exported policy
(`policy.onnx` + `policy.json`) runs in the MuJoCo navigation environment (`--env.mode=policy`) and on the
robot's joint interface.

### Visual-language navigation

A zero-shot agent after UniGoal (Yin et al., CVPR 2025):

- occupancy mapping from depth;
- an incremental 3D scene graph;
- a goal graph built from a category, an instruction or an image;
- graph alignment to choose between exploration, anchor-guided search and approach;
- fast-marching planning.

```bash
qb1-vln --num_scenes=5 --llm=none                         # oracle detector, no language model
qb1-vln --detector=grounded_sam --llm=openai \
        --llm_config.base_url=http://localhost:11434/v1 --llm_config.model=qwen2.5vl:7b
```

The language model client speaks the OpenAI chat API, so Ollama, vLLM and hosted endpoints work
interchangeably. Metrics: success rate, SPL and distance to goal.

### World models

LeWorldModel (Maes et al., 2026) is a JEPA trained end-to-end from pixels: next-embedding prediction plus
the SIGReg regulariser. We extend it with optional state-probe and inverse-dynamics losses. Planning uses
CEM or gradient descent toward the embedding of a goal image.

```bash
qb1-record --output=data/nav.h5 --num_scenes=20 --episodes_per_scene=10        # pixels, twist, base state
qb1-train-wm --dataset=data/nav.h5 --output_dir=outputs/wm                      # ViT-tiny, GPU
qb1-plan-wm --checkpoint=outputs/wm/last.pt --planner.solver=cem                # closed-loop goal reaching
```

Checkpoints are plain `state_dict`s with their config and normalisation statistics, loaded with
`torch.load(..., weights_only=True)`.

### Real robot

```bash
qb1-teleop --client.robot_ip=192.168.234.1
```

`qb1.robots.quadruped.Quadruped` exposes the robot through the `Robot` interface: body-twist actions and
base and joint observations. `LowLevelInterface` gives direct joint control through shared memory, on the
robot's computer. For Nav2, see [ros2/qb1_bridge](ros2/qb1_bridge/README.md).

## Development

```bash
make lint     # ruff + mypy
make test     # pytest (CPU)
```

## Citing

If you use the navigation or world-model components, please cite the original works:

```bibtex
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

## Licence

Apache-2.0. Adapted third-party code is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
