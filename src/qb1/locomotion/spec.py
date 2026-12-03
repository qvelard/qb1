"""Observation/action contract of a locomotion policy.

The same contract is used for training (MuJoCo or Isaac Lab), simulation playback and deployment, and is
saved next to every exported ONNX file. Layout follows the Isaac Lab velocity-tracking task without the
base linear velocity, which is not measured on hardware (it goes to the critic only).

Policy observation, in order:
    base angular velocity (3)        * ang_vel_scale
    projected gravity (3)
    velocity command vx, vy, wz (3)  * command_scale
    leg joint positions - default (12)
    joint velocities (n)             * joint_vel_scale
    previous action (n)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from qb1.description import RobotDescription


@dataclass
class LocomotionSpec:
    joint_names: list[str]
    default_joint_pos: list[float]
    num_leg_joints: int = 12
    kp: float = 40.0
    kd: float = 1.0
    wheel_kd: float = 0.5
    action_scale: float = 0.25
    wheel_action_scale: float = 10.0  # rad/s per unit action
    control_dt: float = 0.02
    ang_vel_scale: float = 1.0
    joint_vel_scale: float = 1.0
    command_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    clip_actions: float = 100.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_description(cls, desc: RobotDescription, **overrides: object) -> LocomotionSpec:
        return cls(joint_names=desc.joint_names, default_joint_pos=desc.default_pose(), **overrides)  # type: ignore[arg-type]

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def num_wheels(self) -> int:
        return self.num_joints - self.num_leg_joints

    @property
    def num_obs(self) -> int:
        return 9 + self.num_leg_joints + 2 * self.num_joints

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> LocomotionSpec:
        raw = json.loads(Path(path).read_text())
        raw["command_scale"] = tuple(raw["command_scale"])
        return cls(**raw)
