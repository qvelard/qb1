"""Zero-shot goal-oriented navigation agent with graph-guided frontier exploration.

Reimplementation of the UniGoal decision loop (Yin et al., CVPR 2025) on top of :mod:`qb1.envs`: occupancy
mapping, an incremental scene graph, goal-graph alignment to choose the exploration stage, frontier scoring
and fast-marching planning to discrete actions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qb1.envs.nav_env import NavAction, NavObservation
from qb1.vln.goal_graph import (
    Alignment,
    GoalGraph,
    align,
    infer_target_position,
    most_correlated_group,
)
from qb1.vln.llm import LanguageModel
from qb1.vln.mapping import MapConfig, OccupancyMap
from qb1.vln.perception import Detector
from qb1.vln.planning import geodesic_distance, next_waypoint, score_frontiers
from qb1.vln.scene_graph import SceneGraph, SceneGraphConfig

DEFAULT_VOCABULARY = [
    "chair",
    "table",
    "sofa",
    "bed",
    "tv",
    "plant",
    "refrigerator",
    "toilet",
    "sink",
    "door",
]


@dataclass
class AgentConfig:
    map: MapConfig = field(default_factory=MapConfig)
    scene_graph: SceneGraphConfig = field(default_factory=SceneGraphConfig)
    success_distance_m: float = 1.0
    robot_radius_m: float = 0.25
    waypoint_step_m: float = 0.5
    turn_step_deg: float = 30.0
    replan_every: int = 10
    frontier_min_size: int = 10
    stage2_min_overlap: float = 0.5
    stage3_min_observations: int = 2
    vocabulary: list[str] = field(default_factory=lambda: list(DEFAULT_VOCABULARY))


@dataclass
class AgentState:
    stage: int = 1
    long_term_goal: np.ndarray | None = None  # cell
    steps: int = 0
    info: dict[str, Any] = field(default_factory=dict)


class GraphNavAgent:
    def __init__(self, detector: Detector, llm: LanguageModel, config: AgentConfig | None = None) -> None:
        self.detector = detector
        self.llm = llm
        self.config = config or AgentConfig()
        self.reset(GoalGraph(target="", nodes=[]))

    def reset(self, goal: GoalGraph) -> None:
        self.goal = goal
        self.map = OccupancyMap(self.config.map)
        self.scene = SceneGraph(self.config.scene_graph)
        self.state = AgentState()
        self._corr_cache: dict[tuple[str, str], float] = {}

    def act(self, obs: NavObservation, collided: bool = False) -> NavAction:
        cfg, st = self.config, self.state
        st.steps += 1
        if collided:
            self.map.mark_obstacle_ahead(obs.position, obs.yaw)
            st.long_term_goal = None
        self.map.update(obs)
        vocabulary = sorted(set(cfg.vocabulary) | set(self.goal.nodes))
        self.scene.update(obs, self.detector(obs, vocabulary))

        alignment = align(self.goal, self.scene)
        target = self.scene.nodes.get(alignment.target_node) if alignment.target_node is not None else None
        traversible = self.map.traversible(cfg.robot_radius_m)
        robot_cell = self.map.world_to_cell(obs.position[:2])
        traversible[robot_cell[0], robot_cell[1]] = True

        if target is not None and target.num_observations >= cfg.stage3_min_observations:
            st.stage = 3
            goal_cells = self._reachable_cells_near(target.points[:, :2], traversible)
            planar = np.min(np.linalg.norm(target.points[:, :2] - obs.position[:2], axis=1))
            st.info = {"target_distance_m": float(planar)}
            if planar <= cfg.success_distance_m * 0.9:
                return NavAction.STOP
            return self._step_toward(goal_cells, traversible, robot_cell, obs)

        if st.long_term_goal is None or st.steps % cfg.replan_every == 0 or self._reached(robot_cell):
            st.long_term_goal = self._select_frontier(alignment, traversible, robot_cell)
        if st.long_term_goal is None:
            return NavAction.TURN_LEFT if st.steps < 12 else NavAction.STOP
        return self._step_toward(st.long_term_goal[None], traversible, robot_cell, obs)

    # -- decisions

    def _select_frontier(
        self, alignment: Alignment, traversible: np.ndarray, robot_cell: np.ndarray
    ) -> np.ndarray | None:
        cfg, st = self.config, self.state
        frontiers = self.map.frontiers(cfg.frontier_min_size)
        if len(frontiers) == 0:
            return None
        res = cfg.map.resolution_m
        from_robot = geodesic_distance(traversible, robot_cell[None])[frontiers[:, 0], frontiers[:, 1]] * res

        guide = None
        if alignment.overlap >= cfg.stage2_min_overlap and len(alignment.matched) >= 2:
            st.stage = 2
            guide = infer_target_position(self.goal, self.scene, alignment)
        else:
            st.stage = 1
            guide = most_correlated_group(self.goal, self.scene, self.llm, self._corr_cache)
        from_guide = None
        if guide is not None:
            guide_cell = np.clip(self.map.world_to_cell(guide), 0, self.map.shape[0] - 1)
            from_guide = (
                geodesic_distance(traversible, guide_cell[None])[frontiers[:, 0], frontiers[:, 1]] * res
            )
        scores = score_frontiers(frontiers, from_robot, from_guide)
        if not np.isfinite(scores).any():
            return None
        st.info = {"num_frontiers": len(frontiers), "guide": guide}
        return frontiers[int(np.argmax(scores))]

    def _step_toward(
        self, goal_cells: np.ndarray, traversible: np.ndarray, robot_cell: np.ndarray, obs: NavObservation
    ) -> NavAction:
        cfg = self.config
        dist = geodesic_distance(traversible, goal_cells)
        step = max(1, int(cfg.waypoint_step_m / cfg.map.resolution_m))
        waypoint = next_waypoint(dist, robot_cell, step)
        if waypoint is None or np.array_equal(waypoint, robot_cell):
            self.state.long_term_goal = None
            return NavAction.TURN_LEFT
        target_xy = self.map.cell_to_world(waypoint)
        heading = math.atan2(target_xy[1] - obs.position[1], target_xy[0] - obs.position[0])
        error = (heading - obs.yaw + math.pi) % (2 * math.pi) - math.pi
        half_turn = math.radians(cfg.turn_step_deg) / 2
        if error > half_turn:
            return NavAction.TURN_LEFT
        if error < -half_turn:
            return NavAction.TURN_RIGHT
        return NavAction.MOVE_FORWARD

    def _reachable_cells_near(self, points_xy: np.ndarray, traversible: np.ndarray) -> np.ndarray:
        cells = np.unique(self.map.world_to_cell(points_xy), axis=0)
        cells = cells[self.map.in_bounds(cells)]
        r = int(self.config.success_distance_m * 0.8 / self.config.map.resolution_m)
        rr, cc = np.nonzero(traversible)
        free = np.stack([rr, cc], axis=1)
        near = np.zeros(len(free), dtype=bool)
        for c in cells[:: max(1, len(cells) // 50)]:
            near |= np.sum((free - c) ** 2, axis=1) <= r * r
        return free[near] if near.any() else cells

    def _reached(self, robot_cell: np.ndarray) -> bool:
        goal = self.state.long_term_goal
        if goal is None:
            return False
        return bool(np.linalg.norm(goal - robot_cell) * self.config.map.resolution_m < 0.5)
