import json

import numpy as np
import pytest

from qb1.envs.mujoco_nav_env import MujocoNavEnv, MujocoNavEnvConfig
from qb1.envs.nav_env import CameraIntrinsics, NavAction, NavObservation
from qb1.sim.scenes import SceneSpec
from qb1.vln.agent import GraphNavAgent
from qb1.vln.evaluation import run_episode
from qb1.vln.goal_graph import align, goal_from_category, goal_from_text, most_correlated_group
from qb1.vln.llm import RuleBasedModel, parse_probability
from qb1.vln.mapping import OccupancyMap
from qb1.vln.perception import Detection, OracleDetector
from qb1.vln.planning import geodesic_distance, next_waypoint, score_frontiers
from qb1.vln.scene_graph import SceneGraph


@pytest.fixture(scope="module")
def env():
    e = MujocoNavEnv(MujocoNavEnvConfig(image_width=160, image_height=120, scene=SceneSpec(seed=1)))
    yield e
    e.close()


def test_cell_world_roundtrip():
    occ = OccupancyMap()
    xy = np.array([[1.23, -4.56], [0.0, 0.0]])
    np.testing.assert_allclose(occ.cell_to_world(occ.world_to_cell(xy)), xy, atol=occ.config.resolution_m)


def test_geodesic_goes_around_wall():
    trav = np.ones((40, 40), dtype=bool)
    trav[5:40, 20] = False
    dist = geodesic_distance(trav, np.array([[30, 30]]))
    assert dist[30, 10] > 30  # straight-line distance is 20, geodesic must detour above the wall
    wp = next_waypoint(dist, np.array([30, 10]), 3)
    assert wp is not None and wp[0] < 30


def test_frontier_scores_reject_close_and_unreachable():
    scores = score_frontiers(np.zeros((3, 2)), np.array([0.5, 3.0, np.inf]))
    assert scores[0] == -np.inf and scores[2] == -np.inf and np.isfinite(scores[1])


def test_environment_motion_and_mapping(env):
    obs, _ = env.reset()
    occ = OccupancyMap()
    occ.update(obs)
    assert occ.explored.sum() > 100
    obs2, done, _, _ = env.step(NavAction.MOVE_FORWARD)
    assert not done and obs2.position[0] == pytest.approx(0.25, abs=1e-6)
    obs3, _, _, _ = env.step(NavAction.TURN_LEFT)
    assert np.degrees(obs3.yaw) == pytest.approx(30.0, abs=1e-6)
    _, done, _, _ = env.step(NavAction.STOP)
    assert done


def test_scene_graph_fuses_repeated_detections():
    intr = CameraIntrinsics.from_fovy(64, 48, 60.0)
    depth = np.full((48, 64), 2.0, dtype=np.float32)
    mask = np.zeros((48, 64), dtype=bool)
    mask[10:30, 20:40] = True
    obs = NavObservation(
        np.zeros((48, 64, 3), np.uint8), depth, np.zeros(3), 0.0, np.array([1.0, 0, 0, 0]), np.eye(4), intr
    )
    graph = SceneGraph()
    for _ in range(3):
        graph.update(obs, [Detection("chair", mask, 0.9)])
    assert len(graph.nodes) == 1
    assert graph.nodes[0].num_observations == 3


def test_goal_parsing_and_alignment():
    reply = json.dumps(
        {
            "target": "cup",
            "objects": ["table"],
            "relations": [{"source": "cup", "relation": "on", "target": "table"}],
        }
    )
    goal = goal_from_text("the cup on the table", lambda prompt, image=None: reply)
    assert goal.target == "cup" and set(goal.nodes) == {"cup", "table"}
    assert goal_from_text("go to the sofa", lambda p, image=None: "not json").target == "sofa"

    graph = SceneGraph()
    obs_pts = np.array([[1.0, 1.0, 0.5]] * 40) + np.random.default_rng(0).normal(0, 0.01, (40, 3))
    from qb1.vln.scene_graph import ObjectNode

    graph.nodes[0] = ObjectNode(0, "table", obs_pts, 0.9)
    a = align(goal, graph)
    assert a.target_node is None and a.matched == {"table": 0} and 0 < a.overlap < 1
    llm = RuleBasedModel({("cup", "table"): 0.9})
    np.testing.assert_allclose(most_correlated_group(goal, graph, llm), [1.0, 1.0], atol=0.05)
    assert parse_probability("about 0.7") == pytest.approx(0.7)


def test_oracle_agent_finds_object(env):
    agent = GraphNavAgent(OracleDetector(env.category_of), RuleBasedModel())
    target = sorted({o.category for o in env.objects})[0]
    env.config.max_steps = 150
    result = run_episode(env, agent, target, seed=0)
    assert result.success, result


def test_goal_from_category():
    assert goal_from_category(" Chair ").nodes == ["chair"]
