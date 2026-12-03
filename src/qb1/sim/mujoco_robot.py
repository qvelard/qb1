"""Thin helpers around a MuJoCo model built from a :class:`RobotDescription`.

MuJoCo orders ``qpos``/``qvel`` by kinematic tree, which interleaves wheel joints with leg joints. Always go
through the index arrays below to read or write joints in canonical order.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from qb1.description import RobotDescription, build_mjcf


@dataclass
class JointIndex:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray


def build_model(desc: RobotDescription, timestep: float = 0.005) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_mjcf(desc, timestep=timestep))


def joint_index(model: mujoco.MjModel, desc: RobotDescription) -> JointIndex:
    ids = [model.joint(n).id for n in desc.joint_names]
    ctrl = [model.actuator(n.replace("_joint", "")).id for n in desc.joint_names]
    return JointIndex(
        qpos=np.array([model.jnt_qposadr[i] for i in ids]),
        qvel=np.array([model.jnt_dofadr[i] for i in ids]),
        ctrl=np.array(ctrl),
    )


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors ``v`` (..., 3) into the body frame given quaternions (..., 4)."""
    w = q_wxyz[..., :1]
    xyz = q_wxyz[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def yaw_from_quat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (q_wxyz[..., i] for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
