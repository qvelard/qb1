"""Quadruped exposed as a :class:`~qb1.robots.robot.Robot` driven by body-velocity commands."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qb1.robots.quadruped.client import ClientConfig, HighLevelClient
from qb1.robots.robot import Robot


@dataclass
class QuadrupedConfig:
    variant: str = "point_foot"
    client: ClientConfig = field(default_factory=ClientConfig)
    connect_timeout_s: float = 5.0
    stand_up_on_connect: bool = True


class Quadruped(Robot):
    name = "quadruped"

    def __init__(self, config: QuadrupedConfig | None = None) -> None:
        self.config = config or QuadrupedConfig()
        self.client = HighLevelClient(self.config.client)

    @property
    def observation_features(self) -> dict[str, Any]:
        return {
            "base.quat_wxyz": (4,),
            "base.ang_vel": (3,),
            "base.lin_vel": (3,),
            "base.position": (3,),
            "joints.pos": (16,),
            "joints.vel": (16,),
        }

    @property
    def action_features(self) -> dict[str, Any]:
        return {"vx": float, "vy": float, "wz": float}

    @property
    def is_connected(self) -> bool:
        return self.client.is_connected

    def connect(self) -> None:
        self.client.start()
        if not self.client.wait_for_connection(self.config.connect_timeout_s):
            self.client.stop()
            raise ConnectionError(
                f"no data from {self.config.client.robot_ip} within {self.config.connect_timeout_s}s"
            )
        self.client.request_control()
        if self.config.stand_up_on_connect:
            self.client.stand_up()
            time.sleep(0.1)

    def get_observation(self) -> dict[str, Any]:
        s = self.client.state()
        return {
            "base.quat_wxyz": s.quat_wxyz.astype(np.float32),
            "base.ang_vel": s.ang_vel_body.astype(np.float32),
            "base.lin_vel": s.lin_vel_body.astype(np.float32),
            "base.position": s.position.astype(np.float32),
            "joints.pos": s.joint_pos.reshape(-1).astype(np.float32),
            "joints.vel": s.joint_vel.reshape(-1).astype(np.float32),
        }

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        c = self.config.client
        sent = {
            "vx": float(np.clip(action["vx"], -c.max_forward_speed, c.max_forward_speed)),
            "vy": float(np.clip(action["vy"], -c.max_lateral_speed, c.max_lateral_speed)),
            "wz": float(np.clip(action["wz"], -c.max_yaw_rate, c.max_yaw_rate)),
        }
        self.client.set_velocity(**sent)
        return sent

    def disconnect(self) -> None:
        if self.client.is_connected:
            self.client.set_velocity(0.0, 0.0, 0.0)
        self.client.stop()
