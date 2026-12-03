"""Velocity-tracking locomotion task in MuJoCo, exposed as an ``rsl_rl`` vectorised environment.

The MDP mirrors the Isaac Lab velocity task (flat terrain): same observation terms, reward terms and
weights, termination on base contact, command resampling, pushes, and friction/mass randomisation. Each
sub-environment owns a copy of the model so that physical parameters can be randomised independently.

This CPU implementation is meant for development, debugging and small runs. Large-scale training should use
the Isaac Lab task in ``isaaclab/`` with the same :class:`LocomotionSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from qb1.description import RobotDescription, load_description
from qb1.locomotion.spec import LocomotionSpec
from qb1.sim.mujoco_robot import build_model, joint_index, quat_rotate_inverse

GRAVITY = np.array([0.0, 0.0, -1.0])


@dataclass
class RewardWeights:
    track_lin_vel_xy: float = 1.5
    track_ang_vel_z: float = 0.75
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.05
    joint_torques: float = -2.0e-4
    joint_acc: float = -2.5e-7
    action_rate: float = -0.01
    feet_air_time: float = 0.25
    flat_orientation: float = -2.5
    tracking_std: float = 0.5
    air_time_threshold: float = 0.5


@dataclass
class LocomotionEnvConfig:
    variant: str = "point_foot"
    num_envs: int = 64
    episode_length_s: float = 20.0
    physics_dt: float = 0.005
    decimation: int = 4
    command_resample_s: float = 10.0
    lin_vel_x_range: tuple[float, float] = (-1.0, 1.0)
    lin_vel_y_range: tuple[float, float] = (-0.5, 0.5)
    ang_vel_z_range: tuple[float, float] = (-1.0, 1.0)
    standing_fraction: float = 0.02
    friction_range: tuple[float, float] = (0.6, 1.2)
    added_base_mass_range: tuple[float, float] = (-1.0, 2.0)
    push_interval_s: tuple[float, float] = (10.0, 15.0)
    push_velocity: float = 0.5
    observation_noise: bool = True
    min_base_height: float = 0.12
    rewards: RewardWeights = field(default_factory=RewardWeights)
    seed: int = 0


class MujocoLocomotionEnv(VecEnv):
    def __init__(
        self, cfg: LocomotionEnvConfig, spec: LocomotionSpec | None = None, device: str = "cpu"
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.desc: RobotDescription = load_description(cfg.variant)
        self.spec = spec or LocomotionSpec.from_description(
            self.desc, control_dt=cfg.physics_dt * cfg.decimation
        )
        self.rng = np.random.default_rng(cfg.seed)

        base_model = build_model(self.desc, timestep=cfg.physics_dt)
        self.idx = joint_index(base_model, self.desc)
        self.models = [self._randomised_model(base_model) for _ in range(cfg.num_envs)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.floor_id = base_model.geom("floor").id
        self.base_geom_id = base_model.geom("base_geom").id
        self.foot_geom_ids = np.array([base_model.geom(n).id for n in self.desc.foot_geom_names])

        n, nj = cfg.num_envs, self.spec.num_joints
        self.num_envs = n
        self.num_actions = nj
        self.max_episode_length = round(cfg.episode_length_s / self.spec.control_dt)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)

        self.default_q = np.asarray(self.spec.default_joint_pos, dtype=np.float64)
        self.n_leg = self.spec.num_leg_joints
        self.actions = np.zeros((n, nj))
        self.last_actions = np.zeros((n, nj))
        self.last_dq = np.zeros((n, nj))
        self.commands = np.zeros((n, 3))
        self.command_timer = np.zeros(n)
        self.push_timer = np.zeros(n)
        self.air_time = np.zeros((n, 4))
        self.last_contact = np.zeros((n, 4), dtype=bool)
        self.episode_sums: dict[str, np.ndarray] = {}

        for i in range(n):
            self._reset_env(i)
        self._obs = self._compute_observations()

    # -- rsl_rl interface

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        clip = self.spec.clip_actions
        self.last_actions = self.actions.copy()
        self.actions = np.clip(actions.detach().cpu().numpy().astype(np.float64), -clip, clip)
        torques = np.zeros((self.num_envs, self.num_actions))
        for i, (m, d) in enumerate(zip(self.models, self.datas, strict=True)):
            for _ in range(self.cfg.decimation):
                torques[i] = self._pd_torques(m, d, self.actions[i])
                d.ctrl[self.idx.ctrl] = torques[i]
                mujoco.mj_step(m, d)

        self.episode_length_buf += 1
        dt = self.spec.control_dt
        self.command_timer -= dt
        self.push_timer -= dt
        resample = np.flatnonzero(self.command_timer <= 0)
        if resample.size:
            self._resample_commands(resample)
        self._apply_pushes(np.flatnonzero(self.push_timer <= 0))

        rewards, terms = self._compute_rewards(torques)
        terminated = self._check_termination()
        time_outs = self.episode_length_buf.cpu().numpy() >= self.max_episode_length
        dones = terminated | time_outs

        extras: dict = {"time_outs": torch.as_tensor(time_outs, device=self.device)}
        done_ids = np.flatnonzero(dones)
        if done_ids.size:
            extras["log"] = {
                f"Episode_Reward/{k}": float(v[done_ids].mean() / self.cfg.episode_length_s)
                for k, v in self.episode_sums.items()
            }
            for env_id in done_ids.tolist():
                self._reset_env(env_id)
        for k, v in terms.items():
            self.episode_sums.setdefault(k, np.zeros(self.num_envs))
            self.episode_sums[k] += v * dt
            self.episode_sums[k][done_ids] = 0.0

        self._obs = self._compute_observations()
        return (
            self._obs,
            torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
            torch.as_tensor(dones, dtype=torch.long, device=self.device),
            extras,
        )

    # -- dynamics

    def _pd_torques(self, m: mujoco.MjModel, d: mujoco.MjData, action: np.ndarray) -> np.ndarray:
        s, nl = self.spec, self.n_leg
        q = d.qpos[self.idx.qpos]
        dq = d.qvel[self.idx.qvel]
        tau = np.empty(s.num_joints)
        q_target = self.default_q[:nl] + s.action_scale * action[:nl]
        tau[:nl] = s.kp * (q_target - q[:nl]) - s.kd * dq[:nl]
        if s.num_wheels:
            tau[nl:] = s.wheel_kd * (s.wheel_action_scale * action[nl:] - dq[nl:])
        lim = m.actuator_ctrlrange[self.idx.ctrl]
        return np.clip(tau, lim[:, 0], lim[:, 1])

    def _randomised_model(self, base: mujoco.MjModel) -> mujoco.MjModel:
        m = mujoco.MjModel.from_xml_string(build_mjcf_cached(self.desc, self.cfg.physics_dt))
        friction = self.rng.uniform(*self.cfg.friction_range)
        m.geom_friction[:, 0] = friction
        base_id = m.body("base").id
        m.body_mass[base_id] += self.rng.uniform(*self.cfg.added_base_mass_range)
        return m

    def _reset_env(self, i: int) -> None:
        m, d = self.models[i], self.datas[i]
        mujoco.mj_resetData(m, d)
        d.qpos[2] = self.desc.standing_height() + 0.03
        yaw = self.rng.uniform(-np.pi, np.pi)
        d.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qpos[self.idx.qpos] = (
            self.default_q * np.r_[self.rng.uniform(0.5, 1.5, self.n_leg), np.ones(self.spec.num_wheels)]
        )
        d.qvel[:6] = self.rng.uniform(-0.5, 0.5, 6)
        mujoco.mj_forward(m, d)
        self.actions[i] = 0.0
        self.last_actions[i] = 0.0
        self.last_dq[i] = 0.0
        self.air_time[i] = 0.0
        self.last_contact[i] = False
        self.episode_length_buf[i] = 0
        self.push_timer[i] = self.rng.uniform(*self.cfg.push_interval_s)
        self._resample_commands(np.array([i]))

    def _resample_commands(self, ids: np.ndarray) -> None:
        c = self.cfg
        k = ids.size
        cmd = np.stack(
            [
                self.rng.uniform(*c.lin_vel_x_range, k),
                self.rng.uniform(*c.lin_vel_y_range, k),
                self.rng.uniform(*c.ang_vel_z_range, k),
            ],
            axis=1,
        )
        cmd[self.rng.random(k) < c.standing_fraction] = 0.0
        self.commands[ids] = cmd
        self.command_timer[ids] = c.command_resample_s

    def _apply_pushes(self, ids: np.ndarray) -> None:
        for i in ids:
            self.datas[i].qvel[:2] = self.rng.uniform(-self.cfg.push_velocity, self.cfg.push_velocity, 2)
            self.push_timer[i] = self.rng.uniform(*self.cfg.push_interval_s)

    # -- state

    def _base_state(self) -> dict[str, np.ndarray]:
        quat = np.stack([d.qpos[3:7] for d in self.datas])
        lin_w = np.stack([d.qvel[0:3] for d in self.datas])
        ang_b = np.stack([d.qvel[3:6] for d in self.datas])  # free-joint angular velocity is body-frame
        return {
            "height": np.array([d.qpos[2] for d in self.datas]),
            "quat": quat,
            "lin_vel_b": quat_rotate_inverse(quat, lin_w),
            "ang_vel_b": ang_b,
            "gravity_b": quat_rotate_inverse(quat, np.broadcast_to(GRAVITY, lin_w.shape)),
            "q": np.stack([d.qpos[self.idx.qpos] for d in self.datas]),
            "dq": np.stack([d.qvel[self.idx.qvel] for d in self.datas]),
        }

    def _contacts(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (foot contacts (n, 4), base contact (n,)) with the floor."""
        feet = np.zeros((self.num_envs, 4), dtype=bool)
        base = np.zeros(self.num_envs, dtype=bool)
        for i, d in enumerate(self.datas):
            g1 = d.contact.geom1[: d.ncon]
            g2 = d.contact.geom2[: d.ncon]
            other = np.where(g1 == self.floor_id, g2, np.where(g2 == self.floor_id, g1, -1))
            other = other[other >= 0]
            base[i] = bool(np.any(other == self.base_geom_id))
            feet[i] = np.isin(self.foot_geom_ids, other)
        return feet, base

    def _compute_observations(self) -> TensorDict:
        s = self._base_state()
        sp = self.spec
        n = self.num_envs
        noise = self.cfg.observation_noise

        def u(scale: float, dim: int) -> np.ndarray:
            return self.rng.uniform(-scale, scale, (n, dim)) if noise else np.zeros((n, dim))

        q_rel = s["q"][:, : self.n_leg] - self.default_q[: self.n_leg]
        dq = s["dq"]
        policy = np.concatenate(
            [
                (s["ang_vel_b"] + u(0.2, 3)) * sp.ang_vel_scale,
                s["gravity_b"] + u(0.05, 3),
                self.commands * np.asarray(sp.command_scale),
                q_rel + u(0.01, self.n_leg),
                (dq + u(1.5, sp.num_joints)) * sp.joint_vel_scale,
                self.actions,
            ],
            axis=1,
        )
        privileged = np.concatenate([s["lin_vel_b"], s["height"][:, None]], axis=1)
        return TensorDict(
            {
                "policy": torch.as_tensor(policy, dtype=torch.float32, device=self.device),
                "privileged": torch.as_tensor(privileged, dtype=torch.float32, device=self.device),
            },
            batch_size=[n],
            device=self.device,
        )

    def _compute_rewards(self, torques: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        w = self.cfg.rewards
        s = self._base_state()
        dt = self.spec.control_dt
        feet, _ = self._contacts()

        lin_err = np.sum((self.commands[:, :2] - s["lin_vel_b"][:, :2]) ** 2, axis=1)
        ang_err = (self.commands[:, 2] - s["ang_vel_b"][:, 2]) ** 2
        dq = s["dq"][:, : self.n_leg]
        joint_acc = np.sum(((dq - self.last_dq[:, : self.n_leg]) / dt) ** 2, axis=1)
        self.last_dq = s["dq"].copy()

        first_contact = feet & ~self.last_contact & (self.air_time > 0)
        self.air_time += dt
        air_reward = np.sum((self.air_time - w.air_time_threshold) * first_contact, axis=1)
        air_reward *= np.linalg.norm(self.commands[:, :2], axis=1) > 0.1
        self.air_time[feet] = 0.0
        self.last_contact = feet

        terms = {
            "track_lin_vel_xy": w.track_lin_vel_xy * np.exp(-lin_err / w.tracking_std**2),
            "track_ang_vel_z": w.track_ang_vel_z * np.exp(-ang_err / w.tracking_std**2),
            "lin_vel_z": w.lin_vel_z * s["lin_vel_b"][:, 2] ** 2,
            "ang_vel_xy": w.ang_vel_xy * np.sum(s["ang_vel_b"][:, :2] ** 2, axis=1),
            "joint_torques": w.joint_torques * np.sum(torques**2, axis=1),
            "joint_acc": w.joint_acc * joint_acc,
            "action_rate": w.action_rate * np.sum((self.actions - self.last_actions) ** 2, axis=1),
            "feet_air_time": (0.0 if self.desc.has_wheels else w.feet_air_time) * air_reward,
            "flat_orientation": w.flat_orientation * np.sum(s["gravity_b"][:, :2] ** 2, axis=1),
        }
        total = sum(terms.values()) * dt
        return np.asarray(total), terms

    def _check_termination(self) -> np.ndarray:
        _, base_contact = self._contacts()
        heights = np.array([d.qpos[2] for d in self.datas])
        return base_contact | (heights < self.cfg.min_base_height)


_MJCF_CACHE: dict[tuple[str, float], str] = {}


def build_mjcf_cached(desc: RobotDescription, timestep: float) -> str:
    from qb1.description import build_mjcf

    key = (desc.name, timestep)
    if key not in _MJCF_CACHE:
        _MJCF_CACHE[key] = build_mjcf(desc, timestep=timestep)
    return _MJCF_CACHE[key]
