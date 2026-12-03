"""Evaluate a trained world model as a goal-image MPC planner in procedural MuJoCo scenes.

Example:
    qb1-plan-wm --checkpoint=outputs/wm/last.pt --num_scenes=5 --episodes_per_scene=5
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import draccus

from qb1.datasets.navigation import ExplorationConfig, ExplorationPolicy
from qb1.envs.mujoco_nav_env import MujocoNavEnv, MujocoNavEnvConfig
from qb1.sim.scenes import SceneSpec
from qb1.world_models.data import Normalizer
from qb1.world_models.evaluation import run_goal_episode, summarize
from qb1.world_models.planner import PlannerConfig, WorldModelPlanner


def _default_env() -> MujocoNavEnvConfig:
    return MujocoNavEnvConfig(
        image_width=224, image_height=224, render_depth=False, render_semantic=False, max_steps=10**9
    )


@dataclass
class PlanWorldModelConfig:
    checkpoint: Path = Path("outputs/world_model/last.pt")
    env: MujocoNavEnvConfig = field(default_factory=_default_env)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    num_scenes: int = 5
    episodes_per_scene: int = 5
    goal_offset: int = 25  # environment steps
    budget: int = 50  # environment steps
    control_dt: float = 0.1
    success_distance_m: float = 0.5
    seed: int = 10_000  # scene seeds disjoint from the default recording seeds
    output: Path | None = None


def _load(spec: Path, device: str) -> tuple:
    """A training checkpoint (.pt), a published directory, or a Hub repo id."""
    from qb1.hub import is_repo_id

    if is_repo_id(spec) or Path(spec).is_dir():
        from qb1.hub.models import load_world_model

        return load_world_model(str(spec), map_location=device)
    from qb1.world_models.jepa import load_checkpoint

    return load_checkpoint(spec, map_location=device)


@draccus.wrap()
def main(cfg: PlanWorldModelConfig) -> None:
    model, ckpt = _load(cfg.checkpoint, cfg.planner.device)
    planner = WorldModelPlanner(model, Normalizer(ckpt["normalizer"]), cfg.planner)
    results = []
    for scene in range(cfg.num_scenes):
        cfg.env.scene = SceneSpec(**{**asdict(cfg.env.scene), "seed": cfg.seed + scene})
        env = MujocoNavEnv(cfg.env)
        for ep in range(cfg.episodes_per_scene):
            goal_policy = ExplorationPolicy(cfg.exploration, seed=(cfg.seed + scene) * 100_003 + ep)
            r = run_goal_episode(
                env,
                planner,
                goal_policy,
                goal_offset=cfg.goal_offset,
                budget=cfg.budget,
                control_dt=cfg.control_dt,
                success_distance_m=cfg.success_distance_m,
            )
            results.append(r)
            print(
                f"scene {scene} ep {ep}: success={r.success} distance {r.initial_distance_m:.2f} -> "
                f"{r.final_distance_m:.2f} m, yaw error {r.final_yaw_error_rad:.2f} rad"
            )
        env.close()
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if cfg.output is not None:
        cfg.output.parent.mkdir(parents=True, exist_ok=True)
        cfg.output.write_text(
            json.dumps({"summary": summary, "episodes": [asdict(r) for r in results]}, indent=2)
        )


if __name__ == "__main__":
    main()
