"""Object-goal navigation episodes and the standard metrics (success, SPL, distance to success)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from qb1.envs.mujoco_nav_env import MujocoNavEnv
from qb1.envs.nav_env import NavAction
from qb1.vln.agent import GraphNavAgent
from qb1.vln.goal_graph import goal_from_category
from qb1.vln.mapping import OccupancyMap
from qb1.vln.planning import geodesic_distance


@dataclass
class EpisodeResult:
    target: str
    success: bool
    spl: float
    distance_to_goal_m: float
    path_length_m: float
    shortest_path_m: float
    steps: int


def ground_truth_map(env: MujocoNavEnv, occupancy: OccupancyMap) -> np.ndarray:
    """Rasterise the scene's static boxes (walls and objects) into an obstacle grid."""
    obstacle = np.zeros(occupancy.shape, dtype=bool)
    m = env.model
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        center, half = env.data.geom_xpos[g][:2], m.geom_size[g][:2]
        lo = occupancy.world_to_cell(center - half)
        hi = occupancy.world_to_cell(center + half)
        lo, hi = np.clip(lo, 0, occupancy.shape[0] - 1), np.clip(hi, 0, occupancy.shape[0] - 1)
        obstacle[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1] = True
    return obstacle


def shortest_path_to_object(
    env: MujocoNavEnv, target: str, success_distance_m: float, robot_radius_m: float
) -> float:
    occ = OccupancyMap()
    occ.obstacle = ground_truth_map(env, occ)
    traversible = occ.traversible(robot_radius_m)
    start = occ.world_to_cell(env.data.qpos[:2])
    traversible[start[0], start[1]] = True
    dist = geodesic_distance(traversible, start[None]) * occ.config.resolution_m
    best = np.inf
    rows, cols = np.nonzero(traversible)
    world = occ.cell_to_world(np.stack([rows, cols], axis=1))
    for obj in env.objects:
        if obj.category != target:
            continue
        geom = env.model.geom(obj.name)
        half = env.model.geom_size[geom.id][:2]
        gap = np.linalg.norm(np.maximum(np.abs(world - np.asarray(obj.position)) - half, 0.0), axis=1)
        ok = gap <= success_distance_m
        if ok.any():
            best = min(best, float(dist[rows[ok], cols[ok]].min()))
    return best


def run_episode(
    env: MujocoNavEnv, agent: GraphNavAgent, target: str, seed: int = 0, success_distance_m: float = 1.0
) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)
    agent.reset(goal_from_category(target))
    shortest = shortest_path_to_object(env, target, success_distance_m, agent.config.robot_radius_m)
    path, collided, steps = 0.0, False, 0
    prev = obs.position[:2].copy()
    done = truncated = False
    while not (done or truncated):
        action = agent.act(obs, collided=collided)
        obs, done, truncated, info = env.step(action)
        collided = info.get("collided", False)
        path += float(np.linalg.norm(obs.position[:2] - prev))
        prev = obs.position[:2].copy()
        steps += 1
        if action == NavAction.STOP:
            break
    distance = min(env.object_distance(o) for o in env.objects if o.category == target)
    success = bool(done) and distance <= success_distance_m
    spl = float(success) * shortest / max(path, shortest) if np.isfinite(shortest) and shortest > 0 else 0.0
    return EpisodeResult(target, success, spl, distance, path, shortest, steps)


def summarize(results: list[EpisodeResult]) -> dict[str, float]:
    if not results:
        return {}
    rows = [asdict(r) for r in results]
    return {
        "episodes": float(len(rows)),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "spl": float(np.mean([r["spl"] for r in rows])),
        "distance_to_goal_m": float(np.mean([r["distance_to_goal_m"] for r in rows])),
    }
