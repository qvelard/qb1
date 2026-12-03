"""Record navigation episodes (pixels, twist actions, base state) in procedural MuJoCo scenes.

Examples:
    qb1-record --output=data/nav.h5 --num_scenes=20 --episodes_per_scene=10 --steps_per_episode=200
    # Also publish as a private LeRobotDataset (needs `hf auth login` and the `hub` extra):
    qb1-record --output=data/nav.h5 --push_to_hub=true --repo_id=stalium/qb1_mujoco_nav_random
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import draccus

from qb1.datasets.hdf5 import EpisodeWriter
from qb1.datasets.navigation import (
    ACTION_NAMES,
    STATE_NAMES,
    ExplorationConfig,
    ExplorationPolicy,
    record_episode,
)
from qb1.envs.mujoco_nav_env import MujocoNavEnv, MujocoNavEnvConfig
from qb1.sim.scenes import SceneSpec


def _default_env() -> MujocoNavEnvConfig:
    return MujocoNavEnvConfig(
        image_width=224, image_height=224, render_depth=False, render_semantic=False, max_steps=10**9
    )


@dataclass
class RecordConfig:
    output: Path = Path("data/nav.h5")
    env: MujocoNavEnvConfig = field(default_factory=_default_env)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    num_scenes: int = 20
    episodes_per_scene: int = 10
    steps_per_episode: int = 200
    control_dt: float = 0.1
    seed: int = 0
    # Hugging Face Hub
    push_to_hub: bool = False
    repo_id: str | None = None  # e.g. stalium/qb1_mujoco_nav_random
    private: bool = True  # simulation data may be made public later; real-robot data stays private


@draccus.wrap()
def main(cfg: RecordConfig) -> None:
    metadata = {
        "action_names": list(ACTION_NAMES),
        "state_names": list(STATE_NAMES),
        "control_dt": cfg.control_dt,
        "variant": cfg.env.variant,
        "mode": cfg.env.mode,
    }
    with EpisodeWriter(cfg.output, metadata) as writer:
        for scene in range(cfg.num_scenes):
            cfg.env.scene = SceneSpec(**{**asdict(cfg.env.scene), "seed": cfg.seed + scene})
            env = MujocoNavEnv(cfg.env)
            for ep in range(cfg.episodes_per_scene):
                policy = ExplorationPolicy(cfg.exploration, seed=(cfg.seed + scene) * 100_003 + ep)
                writer.write_episode(record_episode(env, policy, cfg.steps_per_episode, cfg.control_dt))
            env.close()
            print(f"scene {scene + 1}/{cfg.num_scenes}: {cfg.episodes_per_scene} episodes")
    print(f"wrote {cfg.output}")
    if cfg.push_to_hub:
        if not cfg.repo_id:
            raise ValueError("--push_to_hub=true needs --repo_id=<org>/<name>")
        from qb1.hub.datasets import push_dataset

        push_dataset(cfg.output, cfg.repo_id, private=cfg.private)
        print(f"pushed https://huggingface.co/datasets/{cfg.repo_id} (private={cfg.private})")


if __name__ == "__main__":
    main()
