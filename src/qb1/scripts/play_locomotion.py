"""Roll out an exported locomotion policy in MuJoCo and report velocity tracking.

Also used as the sim-to-sim check for policies trained in Isaac Lab.

Example:
    qb1-play-locomotion --policy=outputs/locomotion/point_foot/policy.onnx --command="[0.5, 0.0, 0.0]"
"""

from dataclasses import dataclass, field
from pathlib import Path

import draccus
import mujoco
import numpy as np

from qb1.description import load_description
from qb1.locomotion.policy import LocomotionPolicy
from qb1.sim.mujoco_robot import build_model, joint_index, quat_rotate_inverse


@dataclass
class PlayLocomotionConfig:
    policy: Path = Path("outputs/locomotion/point_foot/policy.onnx")
    variant: str = "point_foot"
    command: list[float] = field(default_factory=lambda: [0.5, 0.0, 0.0])
    duration_s: float = 10.0
    viewer: bool = False


def rollout(cfg: PlayLocomotionConfig) -> dict[str, float]:
    desc = load_description(cfg.variant)
    policy = LocomotionPolicy(cfg.policy)
    spec = policy.spec
    physics_dt = 0.005
    decimation = round(spec.control_dt / physics_dt)
    model = build_model(desc, timestep=physics_dt)
    data = mujoco.MjData(model)
    idx = joint_index(model, desc)
    data.qpos[idx.qpos] = spec.default_joint_pos
    mujoco.mj_forward(model, data)
    command = np.asarray(cfg.command, dtype=np.float32)
    nl = spec.num_leg_joints
    lim = model.actuator_ctrlrange[idx.ctrl]

    viewer = None
    if cfg.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
    velocities = []
    for _ in range(int(cfg.duration_s / spec.control_dt)):
        q, dq = data.qpos[idx.qpos], data.qvel[idx.qvel]
        obs = policy.observation(data.qpos[3:7], data.qvel[3:6], q, dq, command)
        q_target, wheel_vel = policy.targets(policy.act(obs))
        for _ in range(decimation):
            q, dq = data.qpos[idx.qpos], data.qvel[idx.qvel]
            tau = np.empty(spec.num_joints)
            tau[:nl] = spec.kp * (q_target - q[:nl]) - spec.kd * dq[:nl]
            tau[nl:] = spec.wheel_kd * (wheel_vel - dq[nl:])
            data.ctrl[idx.ctrl] = np.clip(tau, lim[:, 0], lim[:, 1])
            mujoco.mj_step(model, data)
        velocities.append(np.r_[quat_rotate_inverse(data.qpos[3:7], data.qvel[:3])[:2], data.qvel[5]])
        if viewer is not None:
            viewer.sync()
    v = np.asarray(velocities[len(velocities) // 2 :])
    return {
        "vx": float(v[:, 0].mean()),
        "vy": float(v[:, 1].mean()),
        "wz": float(v[:, 2].mean()),
        "tracking_rmse": float(np.sqrt(np.mean((v - command) ** 2))),
        "final_height": float(data.qpos[2]),
    }


@draccus.wrap()
def main(cfg: PlayLocomotionConfig) -> None:
    for k, v in rollout(cfg).items():
        print(f"{k:>14}: {v:+.3f}")


if __name__ == "__main__":
    main()
