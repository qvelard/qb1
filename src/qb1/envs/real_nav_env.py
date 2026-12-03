"""Navigation environment on the real robot, driven from a PC over Ethernet or Wi-Fi.

``step(Twist)`` streams body-twist set-points to the robot's own walking controller at the link profile's
rate for the twist duration, then sends a zero command. The robot does not latch set-points, so if the link
drops it stops on its own; the PC never relies on the last packet arriving.

Poses come from the robot's odometry, expressed in a world frame fixed at ``reset`` (origin at the base,
x along its heading, z up). There is no collision sensing: ``info["collided"]`` is always False.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qb1.envs.nav_env import NavAction, NavEnv, NavEnvConfig, NavObservation, Twist
from qb1.robots.quadruped.client import ClientConfig
from qb1.robots.quadruped.link import LinkProfile, link_profile
from qb1.robots.quadruped.robot import Quadruped, QuadrupedConfig
from qb1.sensors.camera import CameraConfig, FrameSource, make_source

# Base frame (x forward, y left, z up) -> OpenCV camera frame (z forward, x right, y down).
_BASE_TO_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class RealNavEnvConfig(NavEnvConfig):
    link: str = "ethernet"  # ethernet | wifi: rates, timeouts and image size (qb1.robots.quadruped.link)
    robot_ip: str | None = None  # None: the link profile's default
    variant: str = "point_foot"
    client: ClientConfig = field(default_factory=ClientConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    # Camera mounting in the base frame (description/params/*.yaml: camera)
    camera_pos: tuple[float, float, float] = (0.272, 0.0, 0.056)
    camera_pitch_deg: float = 0.0
    # Hardware-in-the-loop speed caps, below the client's full-deflection speeds.
    max_speed: float = 0.3  # m/s, applied to vx and vy
    max_yaw_rate: float = 0.5  # rad/s
    command_rate_hz: float | None = None  # None: the link profile's rate
    stand_up_on_connect: bool = True


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def clip_twist(twist: Twist, max_speed: float, max_yaw_rate: float) -> Twist:
    return Twist(
        vx=float(np.clip(twist.vx, -max_speed, max_speed)),
        vy=float(np.clip(twist.vy, -max_speed, max_speed)),
        wz=float(np.clip(twist.wz, -max_yaw_rate, max_yaw_rate)),
        duration_s=max(0.0, twist.duration_s),
    )


class RealNavEnv(NavEnv):
    config: RealNavEnvConfig

    def __init__(
        self,
        config: RealNavEnvConfig | None = None,
        *,
        robot: Quadruped | None = None,
        camera: FrameSource | None = None,
    ) -> None:
        self.config = c = config or RealNavEnvConfig()
        self.profile: LinkProfile = link_profile(c.link)
        robot_ip = c.robot_ip or self.profile.robot_ip
        if robot_ip is None:
            raise ValueError(f"the {c.link} profile has no default robot address: pass --robot_ip")
        c.client.robot_ip = robot_ip
        self.rate_hz = c.command_rate_hz or self.profile.command_rate_hz
        self.robot = robot or Quadruped(
            QuadrupedConfig(variant=c.variant, client=c.client, stand_up_on_connect=c.stand_up_on_connect)
        )
        self.camera = camera or make_source(c.camera, self.profile.image_max_width)
        self._base_to_cam = np.eye(4)
        self._base_to_cam[:3, :3] = _rot_y(math.radians(c.camera_pitch_deg)) @ _BASE_TO_CV
        self._base_to_cam[:3, 3] = c.camera_pos
        self._origin = np.eye(4)
        self._steps = 0
        self._t0 = time.monotonic()
        if not self.robot.is_connected:
            self.robot.connect()

    # -- NavEnv

    def reset(self, seed: int | None = None) -> tuple[NavObservation, dict[str, Any]]:
        """Stop, then fix the world frame at the current base pose. The robot is not moved."""
        self.stop()
        s = self.robot.client.state()
        self._origin = np.eye(4)
        self._origin[:3, :3] = _rot_z(_yaw(s.quat_wxyz))
        self._origin[:3, 3] = s.position
        self._steps = 0
        self._t0 = time.monotonic()
        return self._observe(), {"link": self.profile.name}

    def step(self, action: NavAction | Twist) -> tuple[NavObservation, bool, bool, dict[str, Any]]:
        if isinstance(action, NavAction):
            if action == NavAction.STOP:
                self.stop()
                return self._observe(), True, False, {"collided": False}
            action = self.primitive(action)
        twist = clip_twist(action, self.config.max_speed, self.config.max_yaw_rate)
        try:
            self._stream(twist)
        finally:
            self.stop()
        self._steps += 1
        truncated = self._steps >= self.config.max_steps
        return self._observe(), False, truncated, {"collided": False, "twist": twist}

    @property
    def world_origin(self) -> np.ndarray:
        """(4, 4) pose of the world frame (fixed at the last ``reset``) in the odometry frame."""
        return self._origin.copy()

    def stop(self) -> None:
        """Zero body twist, repeated per the link profile so that one lost packet does not matter.

        Safe to call at any time.
        """
        p = self.profile
        for i in range(p.stop_repeats):
            if not self.robot.is_connected:
                return
            self.robot.send_action({"vx": 0.0, "vy": 0.0, "wz": 0.0})
            if i + 1 < p.stop_repeats:
                time.sleep(p.stop_spacing_s)

    def emergency_stop(self) -> None:
        self.robot.client.emergency_stop()

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self.camera.close()
            self.robot.disconnect()

    # -- internals

    def _stream(self, twist: Twist) -> None:
        period = 1.0 / self.rate_hz
        end = time.monotonic() + twist.duration_s
        action = {"vx": twist.vx, "vy": twist.vy, "wz": twist.wz}
        next_send = time.monotonic()
        while (now := time.monotonic()) < end:
            if not self.robot.is_connected:
                raise ConnectionError("lost the robot's state stream")
            self.robot.send_action(action)
            next_send += period
            time.sleep(max(0.0, min(next_send, end) - now))

    def _world_pose(self) -> np.ndarray:
        s = self.robot.client.state()
        pose = np.eye(4)
        pose[:3, :3] = _rot(s.quat_wxyz)
        pose[:3, 3] = s.position
        return np.linalg.inv(self._origin) @ pose

    def _observe(self) -> NavObservation:
        rgb, depth = self.camera.read()
        pose = self._world_pose()
        w = pose[:3, :3]
        yaw = math.atan2(w[1, 0], w[0, 0])
        quat = _quat_from_rot(w)
        if depth is None:
            depth = np.zeros(rgb.shape[:2], dtype=np.float32)
        return NavObservation(
            rgb=rgb,
            depth=depth,
            position=pose[:3, 3].copy(),
            yaw=yaw,
            quat_wxyz=quat,
            camera_pose=pose @ self._base_to_cam,
            intrinsics=self.camera.intrinsics,
            time_s=time.monotonic() - self._t0,
        )


def _quat_from_rot(r: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return np.array([w, x, y, z])
