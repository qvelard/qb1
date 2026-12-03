"""Navigation environment contract shared by simulation and hardware.

An agent sees an RGB-D frame from the head camera plus the base pose, and acts either with discrete
navigation actions (Habitat-style: stop, move forward, turn left, turn right) or with a body twist held for a
fixed duration. Poses are expressed in a world frame fixed at reset, x forward, y left, z up.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np


class NavAction(IntEnum):
    STOP = 0
    MOVE_FORWARD = 1
    TURN_LEFT = 2
    TURN_RIGHT = 3


@dataclass(frozen=True)
class Twist:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    duration_s: float = 0.5


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fovy(cls, width: int, height: int, fovy_deg: float) -> CameraIntrinsics:
        fy = 0.5 * height / math.tan(math.radians(fovy_deg) / 2)
        return cls(width, height, fy, fy, (width - 1) / 2, (height - 1) / 2)

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass
class NavObservation:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32, metres; 0 marks invalid pixels
    position: np.ndarray  # (3,) base position in the world frame
    yaw: float  # base heading, rad
    quat_wxyz: np.ndarray  # (4,) full base orientation
    camera_pose: np.ndarray  # (4, 4) camera-to-world transform, OpenCV camera convention (z forward, y down)
    intrinsics: CameraIntrinsics
    semantic: np.ndarray | None = None  # (H, W) int32 instance ids, simulation only
    time_s: float = 0.0


@dataclass
class NavEnvConfig:
    forward_step_m: float = 0.25
    turn_step_deg: float = 30.0
    max_steps: int = 500
    min_depth_m: float = 0.1
    max_depth_m: float = 10.0
    extra: dict[str, Any] = field(default_factory=dict)


class NavEnv(abc.ABC):
    """Episodic navigation environment. ``step`` blocks until the motion primitive is finished."""

    config: NavEnvConfig

    @abc.abstractmethod
    def reset(self, seed: int | None = None) -> tuple[NavObservation, dict[str, Any]]: ...

    @abc.abstractmethod
    def step(self, action: NavAction | Twist) -> tuple[NavObservation, bool, bool, dict[str, Any]]:
        """Return (observation, terminated, truncated, info). ``STOP`` terminates the episode."""

    def close(self) -> None:  # noqa: B027 - optional hook
        pass

    def primitive(self, action: NavAction) -> Twist:
        """Convert a discrete action to the twist that realises it at nominal speeds."""
        c = self.config
        speed, yaw_rate = 0.3, math.radians(60.0)
        if action == NavAction.MOVE_FORWARD:
            return Twist(vx=speed, duration_s=c.forward_step_m / speed)
        if action in (NavAction.TURN_LEFT, NavAction.TURN_RIGHT):
            sign = 1.0 if action == NavAction.TURN_LEFT else -1.0
            return Twist(wz=sign * yaw_rate, duration_s=math.radians(c.turn_step_deg) / yaw_rate)
        return Twist(duration_s=0.0)


def depth_to_points(depth: np.ndarray, intrinsics: CameraIntrinsics, stride: int = 1) -> np.ndarray:
    """Back-project a metric depth image to camera-frame points (N, 3), OpenCV convention."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    valid = z > 0
    x = (u[valid] - intrinsics.cx) * z[valid] / intrinsics.fx
    y = (v[valid] - intrinsics.cy) * z[valid] / intrinsics.fy
    return np.stack([x, y, z[valid]], axis=1)
