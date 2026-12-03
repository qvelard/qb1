# qb1-isaaclab

Isaac Lab tasks for training locomotion policies at scale (thousands of parallel environments on GPU).
They share their observation/action contract with the MuJoCo task in `qb1.locomotion`, so a policy trained
here is exported to the same `policy.onnx` + `policy.json` format and can be checked in MuJoCo before
deployment.

| Task | Variant | Terrain |
|---|---|---|
| `Qb1-Velocity-Flat-PointFoot-v0` | point foot | plane |
| `Qb1-Velocity-Rough-PointFoot-v0` | point foot | Isaac Lab rough terrain generator, curriculum |
| `Qb1-Velocity-Flat-WheelLeg-v0` | wheel leg | plane |

## Install

Requires an Isaac Lab installation (3.x, Isaac Sim 5.x, NVIDIA RTX GPU).

```bash
pip install -e .            # qb1, from the repository root
pip install -e isaaclab     # this package
```

## Train and export

Use the Isaac Lab unified entry points; `--external_callback` registers the tasks:

```bash
python <isaaclab>/scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task Qb1-Velocity-Flat-PointFoot-v0 --headless --external_callback qb1_isaaclab.register_tasks
```

`play.py` exports `policy.onnx` to `<log_dir>/exported/`:

```bash
python <isaaclab>/scripts/reinforcement_learning/play.py --rl_library rsl_rl \
    --task Qb1-Velocity-Flat-PointFoot-v0 --external_callback qb1_isaaclab.register_tasks
```

Write the matching spec next to it:

```bash
qb1-locomotion-spec --variant=point_foot --output=<log_dir>/exported/policy.json
```

## Sim-to-sim check

```bash
qb1-play-locomotion --variant=point_foot --policy=outputs/locomotion/point_foot/policy.onnx
```

The MuJoCo rollout uses explicit PD control with the gains stored in the spec, matching the
`IdealPDActuatorCfg` actuators used here.

This package is not exercised by the CPU test suite.
