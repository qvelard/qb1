"""Evaluate the graph-guided navigation agent on object-goal episodes in procedural MuJoCo scenes.

Examples:
    # Oracle detector, no language model (co-occurrence prior disabled): tests mapping/exploration/planning.
    qb1-vln --num_scenes=5 --llm=none

    # Open-vocabulary detector and a local VLM served by Ollama.
    qb1-vln --detector=grounded_sam --llm=openai --llm_config.model=qwen2.5vl:7b
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import draccus

from qb1.envs.mujoco_nav_env import MujocoNavEnv, MujocoNavEnvConfig
from qb1.sim.scenes import SceneSpec
from qb1.vln.agent import AgentConfig, GraphNavAgent
from qb1.vln.evaluation import run_episode, summarize
from qb1.vln.llm import OpenAICompatibleConfig, OpenAICompatibleModel, RuleBasedModel
from qb1.vln.perception import GroundedSamConfig, GroundedSamDetector, OracleDetector


@dataclass
class RunVLNConfig:
    env: MujocoNavEnvConfig = field(default_factory=MujocoNavEnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    detector: str = "oracle"  # oracle | grounded_sam
    detector_config: GroundedSamConfig = field(default_factory=GroundedSamConfig)
    llm: str = "none"  # none | openai
    llm_config: OpenAICompatibleConfig = field(default_factory=OpenAICompatibleConfig)
    num_scenes: int = 5
    targets_per_scene: int = 2
    output: Path | None = None


@draccus.wrap()
def main(cfg: RunVLNConfig) -> None:
    llm = OpenAICompatibleModel(cfg.llm_config) if cfg.llm == "openai" else RuleBasedModel()
    results = []
    for scene_seed in range(cfg.num_scenes):
        cfg.env.scene = SceneSpec(**{**cfg.env.scene.__dict__, "seed": scene_seed})
        env = MujocoNavEnv(cfg.env)
        detector = (
            GroundedSamDetector(cfg.detector_config)
            if cfg.detector == "grounded_sam"
            else OracleDetector(env.category_of)
        )
        agent = GraphNavAgent(detector, llm, cfg.agent)
        for target in sorted({o.category for o in env.objects})[: cfg.targets_per_scene]:
            result = run_episode(
                env, agent, target, seed=scene_seed, success_distance_m=cfg.agent.success_distance_m
            )
            results.append(result)
            print(
                f"scene {scene_seed} {target:>12}: success={result.success} spl={result.spl:.2f} "
                f"dtg={result.distance_to_goal_m:.2f}m steps={result.steps}"
            )
        env.close()
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if cfg.output is not None:
        cfg.output.parent.mkdir(parents=True, exist_ok=True)
        cfg.output.write_text(
            json.dumps({"summary": summary, "episodes": [r.__dict__ for r in results]}, indent=2)
        )


if __name__ == "__main__":
    main()
