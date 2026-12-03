"""MuJoCo implementation of :class:`NavEnv`.

Two motion modes:

* ``kinematic``: the base follows the commanded twist exactly at standing height, legs fixed at the default
  pose. Moves that would penetrate an obstacle are rejected. Use it to develop navigation agents without a
  locomotion policy.
* ``policy``: an exported locomotion policy tracks the twist with full physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from qb1.description import load_description
from qb1.envs.nav_env import CameraIntrinsics, NavAction, NavEnv, NavEnvConfig, NavObservation, Twist
from qb1.sim.mujoco_robot import joint_index, yaw_from_quat
from qb1.sim.scenes import SceneObject, SceneSpec, build_scene

# MuJoCo cameras look along -z with y up; OpenCV looks along +z with y down.
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass
class MujocoNavEnvConfig(NavEnvConfig):
    variant: str = "point_foot"
    mode: str = "kinematic"  # "kinematic" or "policy"
    policy_path: Path | None = None
    scene: SceneSpec = field(default_factory=SceneSpec)
    image_width: int | None = None  # defaults to the description's camera
    image_height: int | None = None
    physics_dt: float = 0.005
    render_depth: bool = True
    render_semantic: bool = True


class MujocoNavEnv(NavEnv):
    def __init__(self, config: MujocoNavEnvConfig | None = None) -> None:
        self.config: MujocoNavEnvConfig = config or MujocoNavEnvConfig()
        c = self.config
        self.desc = load_description(c.variant)
        xml, self.objects = build_scene(self.desc, c.scene, timestep=c.physics_dt)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.idx = joint_index(self.model, self.desc)
        self.cam_id = self.model.camera("front").id
        cam = self.desc.camera
        w, h = c.image_width or cam.width, c.image_height or cam.height
        self.intrinsics = CameraIntrinsics.from_fovy(w, h, float(self.model.cam_fovy[self.cam_id]))
        self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._robot_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] != 0}
        self._object_geom_ids = {self.model.geom(o.name).id: o for o in self.objects}
        self._steps = 0
        self._policy = None
        if c.mode == "policy":
            from qb1.locomotion.policy import LocomotionPolicy

            if c.policy_path is None:
                raise ValueError("policy mode requires policy_path")
            self._policy = LocomotionPolicy(c.policy_path)
        elif c.mode != "kinematic":
            raise ValueError(f"unknown mode {c.mode!r}")

    # -- NavEnv

    def reset(self, seed: int | None = None) -> tuple[NavObservation, dict[str, Any]]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = self.desc.standing_height() + (0.0 if self._policy is None else 0.03)
        self.data.qpos[self.idx.qpos] = self.desc.default_pose()
        mujoco.mj_forward(self.model, self.data)
        if self._policy is not None:
            self._policy.reset()
            self._run_policy(Twist(duration_s=1.0))  # settle
        self._steps = 0
        return self._observe(), {"objects": self.objects}

    def step(self, action: NavAction | Twist) -> tuple[NavObservation, bool, bool, dict[str, Any]]:
        self._steps += 1
        info: dict[str, Any] = {"collided": False}
        if isinstance(action, NavAction) and action == NavAction.STOP:
            return self._observe(), True, False, info
        twist = action if isinstance(action, Twist) else self.primitive(action)
        if self._policy is None:
            info["collided"] = self._move_kinematic(twist)
        else:
            self._run_policy(twist)
        truncated = self._steps >= self.config.max_steps
        return self._observe(), False, truncated, info

    def close(self) -> None:
        self._renderer.close()

    # -- ground truth helpers

    def object_distance(self, obj: SceneObject) -> float:
        """Planar distance from the base to the object's bounding box surface."""
        geom = self.model.geom(obj.name)
        half = self.model.geom_size[geom.id][:2]
        d = np.abs(self.data.qpos[:2] - np.asarray(obj.position)) - half
        return float(np.linalg.norm(np.maximum(d, 0.0)))

    # -- internals

    def _move_kinematic(self, twist: Twist) -> bool:
        n = max(1, math.ceil(twist.duration_s / 0.05))
        dt = twist.duration_s / n
        collided = False
        for _ in range(n):
            qpos_prev = self.data.qpos.copy()
            yaw = float(yaw_from_quat(self.data.qpos[3:7]))
            c, s = math.cos(yaw), math.sin(yaw)
            self.data.qpos[0] += (c * twist.vx - s * twist.vy) * dt
            self.data.qpos[1] += (s * twist.vx + c * twist.vy) * dt
            yaw += twist.wz * dt
            self.data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            mujoco.mj_forward(self.model, self.data)
            if self._hits_obstacle():
                self.data.qpos[:] = qpos_prev
                mujoco.mj_forward(self.model, self.data)
                collided = True
                break
        self.data.time += twist.duration_s
        return collided

    def _hits_obstacle(self) -> bool:
        floor = self.model.geom("floor").id
        for g1, g2 in zip(
            self.data.contact.geom1[: self.data.ncon], self.data.contact.geom2[: self.data.ncon], strict=True
        ):
            pair = {int(g1), int(g2)}
            if floor in pair:
                continue
            if pair & self._robot_geoms and pair - self._robot_geoms:
                return True
        return False

    def _run_policy(self, twist: Twist) -> None:
        assert self._policy is not None
        spec = self._policy.spec
        decimation = round(spec.control_dt / self.config.physics_dt)
        nl = spec.num_leg_joints
        lim = self.model.actuator_ctrlrange[self.idx.ctrl]
        command = np.array([twist.vx, twist.vy, twist.wz], dtype=np.float32)
        for _ in range(max(1, round(twist.duration_s / spec.control_dt))):
            d = self.data
            obs = self._policy.observation(
                d.qpos[3:7], d.qvel[3:6], d.qpos[self.idx.qpos], d.qvel[self.idx.qvel], command
            )
            q_target, wheel_vel = self._policy.targets(self._policy.act(obs))
            for _ in range(decimation):
                q, dq = d.qpos[self.idx.qpos], d.qvel[self.idx.qvel]
                tau = np.empty(spec.num_joints)
                tau[:nl] = spec.kp * (q_target - q[:nl]) - spec.kd * dq[:nl]
                tau[nl:] = spec.wheel_kd * (wheel_vel - dq[nl:])
                d.ctrl[self.idx.ctrl] = np.clip(tau, lim[:, 0], lim[:, 1])
                mujoco.mj_step(self.model, d)

    def _camera_pose(self) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = self.data.cam_xmat[self.cam_id].reshape(3, 3) @ _GL_TO_CV
        pose[:3, 3] = self.data.cam_xpos[self.cam_id]
        return pose

    def _observe(self) -> NavObservation:
        r, d = self._renderer, self.data
        r.update_scene(d, camera=self.cam_id)
        rgb = r.render().copy()
        c = self.config
        if c.render_depth:
            r.enable_depth_rendering()
            r.update_scene(d, camera=self.cam_id)
            depth = r.render().astype(np.float32)
            r.disable_depth_rendering()
            depth[(depth < c.min_depth_m) | (depth > c.max_depth_m)] = 0.0
        else:
            depth = np.zeros(rgb.shape[:2], dtype=np.float32)
        semantic = None
        if c.render_semantic:
            r.enable_segmentation_rendering()
            r.update_scene(d, camera=self.cam_id)
            seg = r.render()
            r.disable_segmentation_rendering()
            geom_ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
            semantic = np.where(np.isin(geom_ids, list(self._object_geom_ids)), geom_ids, -1).astype(np.int32)
        quat = d.qpos[3:7].copy()
        return NavObservation(
            rgb=rgb,
            depth=depth,
            position=d.qpos[:3].copy(),
            yaw=float(yaw_from_quat(quat)),
            quat_wxyz=quat,
            camera_pose=self._camera_pose(),
            intrinsics=self.intrinsics,
            semantic=semantic,
            time_s=float(d.time),
        )

    def category_of(self, instance_id: int) -> str | None:
        obj = self._object_geom_ids.get(int(instance_id))
        return obj.category if obj else None
