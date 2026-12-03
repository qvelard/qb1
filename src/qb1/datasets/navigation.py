"""Navigation episodes for world-model training: pixels, planar twist actions and base state.

Columns written per step t (the action is the one executed after observing frame t):

- ``pixels``: (H, W, 3) uint8 front camera image;
- ``action``: (3,) commanded body twist ``[vx, vy, wz]`` in m/s and rad/s;
- ``state``: (7,) ``[x, y, cos(yaw), sin(yaw), vx, vy, wz]``, velocities measured in the body frame over
  the previous step (zero at t = 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qb1.envs.nav_env import NavEnv, NavObservation, Twist

STATE_NAMES = ("x", "y", "cos_yaw", "sin_yaw", "vx", "vy", "wz")
ACTION_NAMES = ("vx", "vy", "wz")


@dataclass
class ExplorationConfig:
    """Smoothed random twists: a target twist resampled every ``hold_steps`` and low-pass filtered."""

    vx_range: tuple[float, float] = (-0.2, 0.6)
    vy_range: tuple[float, float] = (-0.2, 0.2)
    wz_range: tuple[float, float] = (-0.8, 0.8)
    hold_steps: int = 10
    smoothing: float = 0.7  # weight of the previous command
    recovery_steps: int = 6  # turn in place this many steps after a collision


class ExplorationPolicy:
    def __init__(self, config: ExplorationConfig | None = None, seed: int = 0) -> None:
        self.config = config or ExplorationConfig()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self._command: np.ndarray = np.zeros(3)
        self._target: np.ndarray = np.zeros(3)
        self._step = 0
        self._recovery = 0
        self._recovery_wz = 0.0

    def _sample(self) -> np.ndarray:
        c = self.config
        return np.array([self.rng.uniform(*r) for r in (c.vx_range, c.vy_range, c.wz_range)])

    def __call__(self, collided: bool = False) -> np.ndarray:
        c = self.config
        if collided:
            self._recovery = c.recovery_steps
            self._recovery_wz = float(self.rng.choice([-1.0, 1.0]) * c.wz_range[1])
        if self._recovery > 0:
            self._recovery -= 1
            self._command = np.array([0.0, 0.0, self._recovery_wz])
            return self._command.copy()
        if self._step % c.hold_steps == 0:
            self._target = self._sample()
        self._step += 1
        self._command = c.smoothing * self._command + (1 - c.smoothing) * self._target
        return self._command.copy()


def to_twist(action: np.ndarray, duration_s: float) -> Twist:
    """``[vx, vy, wz]`` array -> :class:`Twist`."""
    return Twist(vx=float(action[0]), vy=float(action[1]), wz=float(action[2]), duration_s=duration_s)


def base_state(obs: NavObservation, previous: NavObservation | None, dt: float) -> np.ndarray:
    vel: np.ndarray = np.zeros(3)
    if previous is not None and dt > 0:
        d = obs.position[:2] - previous.position[:2]
        c, s = math.cos(previous.yaw), math.sin(previous.yaw)
        dyaw = (obs.yaw - previous.yaw + math.pi) % (2 * math.pi) - math.pi
        vel = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], dyaw]) / dt
    return np.array([obs.position[0], obs.position[1], math.cos(obs.yaw), math.sin(obs.yaw), *vel])


def record_episode(
    env: NavEnv, policy: ExplorationPolicy, num_steps: int, control_dt: float
) -> dict[str, np.ndarray]:
    obs, _ = env.reset()
    policy.reset()
    pixels, actions, states = [], [], []
    previous: NavObservation | None = None
    collided = False
    for _ in range(num_steps):
        action = policy(collided)
        pixels.append(obs.rgb)
        states.append(base_state(obs, previous, control_dt))
        actions.append(action)
        previous = obs
        obs, _, _, info = env.step(to_twist(action, control_dt))
        collided = bool(info.get("collided", False))
    return {
        "pixels": np.stack(pixels).astype(np.uint8),
        "action": np.stack(actions).astype(np.float32),
        "state": np.stack(states).astype(np.float32),
    }
