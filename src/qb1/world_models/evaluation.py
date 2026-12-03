"""Closed-loop goal-reaching evaluation of a world-model planner in a navigation environment.

Protocol (as in LeWM's evaluation): from the start pose, execute ``goal_offset`` steps of the exploration
policy and keep the final image as the goal; reset to the start pose and let the planner act for
``budget`` steps toward that image. Success means ending within ``success_distance_m`` of the goal
position and ``success_yaw_rad`` of its heading.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from qb1.datasets.navigation import ExplorationPolicy, to_twist
from qb1.envs.nav_env import NavEnv
from qb1.world_models.planner import WorldModelPlanner


@dataclass
class GoalEpisodeResult:
    success: bool
    initial_distance_m: float
    final_distance_m: float
    final_yaw_error_rad: float
    steps: int


def _errors(
    position: np.ndarray, yaw: float, goal_position: np.ndarray, goal_yaw: float
) -> tuple[float, float]:
    dist = float(np.linalg.norm(position[:2] - goal_position[:2]))
    dyaw = abs((yaw - goal_yaw + math.pi) % (2 * math.pi) - math.pi)
    return dist, dyaw


def run_goal_episode(
    env: NavEnv,
    planner: WorldModelPlanner,
    goal_policy: ExplorationPolicy,
    *,
    goal_offset: int,
    budget: int,
    control_dt: float,
    success_distance_m: float = 0.5,
    success_yaw_rad: float = math.radians(30),
) -> GoalEpisodeResult:
    obs, _ = env.reset()
    goal_policy.reset()
    collided = False
    for _ in range(goal_offset):
        obs, _, _, info = env.step(to_twist(goal_policy(collided), control_dt))
        collided = bool(info.get("collided", False))
    goal_position, goal_yaw = obs.position.copy(), obs.yaw
    planner.set_goal(obs.rgb)

    obs, _ = env.reset()
    initial, _ = _errors(obs.position, obs.yaw, goal_position, goal_yaw)
    executed = planner.config.receding_horizon * planner.frameskip
    queue: list[np.ndarray] = []
    for _ in range(budget):
        if not queue:
            queue = list(planner.plan(obs.rgb)[:executed])
        obs, _, _, _ = env.step(to_twist(queue.pop(0), control_dt))
    dist, dyaw = _errors(obs.position, obs.yaw, goal_position, goal_yaw)
    return GoalEpisodeResult(
        success=dist <= success_distance_m and dyaw <= success_yaw_rad,
        initial_distance_m=initial,
        final_distance_m=dist,
        final_yaw_error_rad=dyaw,
        steps=budget,
    )


def summarize(results: list[GoalEpisodeResult]) -> dict[str, float]:
    if not results:
        return {}
    rows = [asdict(r) for r in results]
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "initial_distance_m": float(np.mean([r["initial_distance_m"] for r in rows])),
        "final_distance_m": float(np.mean([r["final_distance_m"] for r in rows])),
        "final_yaw_error_rad": float(np.mean([r["final_yaw_error_rad"] for r in rows])),
    }
