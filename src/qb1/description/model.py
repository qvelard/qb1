"""Parametric robot description shared by the MJCF and URDF generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import yaml

LEGS: tuple[str, ...] = ("FL", "FR", "RL", "RR")
"""Canonical leg order used everywhere in this package (actions, observations, datasets)."""

LEG_JOINTS: tuple[str, ...] = ("abad", "hip", "knee")


@dataclass(frozen=True)
class BaseParams:
    mass: float
    size: tuple[float, float, float]
    com: tuple[float, float, float]


@dataclass(frozen=True)
class LegParams:
    hip_offset: tuple[float, float]
    thigh_offset_y: float
    thigh_length: float
    calf_length: float
    abad_mass: float
    thigh_mass: float
    calf_mass: float
    foot_mass: float
    foot_radius: float
    limits: dict[str, tuple[float, float]]
    effort_limit: float
    velocity_limit: float
    armature: float
    damping: float
    frictionloss: float


@dataclass(frozen=True)
class WheelParams:
    radius: float
    width: float
    mass: float
    lateral_offset: float
    effort_limit: float
    velocity_limit: float


@dataclass(frozen=True)
class CameraParams:
    pos: tuple[float, float, float]
    pitch_deg: float
    width: int
    height: int
    fovy_deg: float


@dataclass(frozen=True)
class RobotDescription:
    name: str
    base: BaseParams
    legs: LegParams
    wheel: WheelParams | None
    default_joint_pos: dict[str, float]
    camera: CameraParams
    extra: dict = field(default_factory=dict)

    @property
    def has_wheels(self) -> bool:
        return self.wheel is not None

    @property
    def joint_names(self) -> list[str]:
        """Actuated joints in canonical order: all leg joints leg by leg, then wheels."""
        names = [f"{leg}_{j}_joint" for leg in LEGS for j in LEG_JOINTS]
        if self.has_wheels:
            names += [f"{leg}_wheel_joint" for leg in LEGS]
        return names

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def foot_site_names(self) -> list[str]:
        return [f"{leg}_foot_site" for leg in LEGS]

    @property
    def foot_geom_names(self) -> list[str]:
        suffix = "wheel" if self.has_wheels else "foot"
        return [f"{leg}_{suffix}_geom" for leg in LEGS]

    def default_pose(self) -> list[float]:
        """Nominal standing configuration in canonical joint order."""
        q = [self.default_joint_pos[j] for _ in LEGS for j in LEG_JOINTS]
        if self.has_wheels:
            q += [0.0] * len(LEGS)
        return q

    def standing_height(self) -> float:
        """Approximate base height when standing at the default pose on flat ground."""
        import math

        hip = self.default_joint_pos["hip"]
        knee = self.default_joint_pos["knee"]
        z = self.legs.thigh_length * math.cos(hip) + self.legs.calf_length * math.cos(hip + knee)
        contact = self.wheel.radius if self.wheel else self.legs.foot_radius
        return z + contact


def _tuple(x: list | tuple) -> tuple:
    return tuple(float(v) for v in x)


def load_description(variant_or_path: str | Path) -> RobotDescription:
    """Load a description by variant name (``point_foot``, ``wheel_leg``) or YAML path."""
    path = Path(variant_or_path)
    if path.suffix not in {".yaml", ".yml"}:
        text = resources.files("qb1.description").joinpath(f"params/{variant_or_path}.yaml").read_text()
    else:
        text = path.read_text()
    raw = yaml.safe_load(text)

    legs = dict(raw["legs"])
    legs["hip_offset"] = _tuple(legs["hip_offset"])
    legs["limits"] = {k: _tuple(v) for k, v in legs["limits"].items()}
    wheel = WheelParams(**raw["wheel"]) if raw.get("wheel") else None
    cam = dict(raw["camera"])
    cam["pos"] = _tuple(cam["pos"])

    return RobotDescription(
        name=raw["name"],
        base=BaseParams(
            mass=raw["base"]["mass"], size=_tuple(raw["base"]["size"]), com=_tuple(raw["base"]["com"])
        ),
        legs=LegParams(**legs),
        wheel=wheel,
        default_joint_pos={k: float(v) for k, v in raw["default_joint_pos"].items()},
        camera=CameraParams(**cam),
    )
