"""Hardware-in-the-loop runs on the real robot, driven from this PC over Ethernet or Wi-Fi.

Tasks:

- ``record``: keyboard teleoperation, recorded as navigation episodes (HDF5), optionally pushed to a
  **private** Hub dataset. Keys: w/s forward/backward, a/d strafe, q/e turn, space stop, Enter end episode,
  Esc quit.
- ``wm_goal``: world-model goal reaching. Place the robot at the goal and press Enter (goal image), place it
  back at the start and press Enter; the planner then drives for ``budget`` steps. Distances come from
  odometry.
- ``vln``: zero-shot object navigation to ``target``. Needs a camera with depth.

Ctrl-C sends a zero command before exiting. Read SAFETY.md first.

Examples:
    qb1-hil --task=record --env.link=ethernet --output=data/real_nav.h5
    qb1-hil --task=wm_goal --env.link=wifi --env.robot_ip=<address> \
            --checkpoint=stalium/qb1_wm_conv64_mujoco_nav \
            --env.camera.source=opencv --env.camera.url=rtsp://<address>/front
"""

import json
import math
import select
import sys
import termios
import time
import tty
from dataclasses import dataclass, field
from pathlib import Path

import draccus
import numpy as np

from qb1.envs.nav_env import NavAction, NavObservation
from qb1.envs.real_nav_env import RealNavEnv, RealNavEnvConfig


@dataclass
class HilConfig:
    task: str = "record"  # record | wm_goal | vln
    env: RealNavEnvConfig = field(default_factory=RealNavEnvConfig)
    control_dt: float = 0.1  # one environment step, s
    # record
    output: Path = Path("data/real_nav.h5")
    episodes: int = 1
    max_steps_per_episode: int = 600
    teleop_step: float = 0.05  # set-point increment per key press
    repo_id: str | None = None  # push the recording to this Hub dataset (always private)
    # wm_goal
    checkpoint: str = "outputs/world_model/last.pt"
    budget: int = 100  # environment steps
    device: str = "cpu"
    # vln
    target: str = "chair"
    llm: str = "none"  # none | openai
    report: Path | None = None


_AXES = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "q": (2, 1), "e": (2, -1)}


def _key(timeout: float) -> str | None:
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if ready else None


def _wait_enter(prompt: str) -> None:
    input(f"{prompt} [Enter] ")


def _record(env: RealNavEnv, cfg: HilConfig) -> dict:
    from qb1.datasets.hdf5 import EpisodeWriter
    from qb1.datasets.navigation import ACTION_NAMES, STATE_NAMES, base_state, to_twist

    c = env.config
    metadata = {
        "action_names": list(ACTION_NAMES),
        "state_names": list(STATE_NAMES),
        "control_dt": cfg.control_dt,
        "variant": c.variant,
        "mode": "real",
        "link": c.link,
    }
    limits = (c.max_speed, c.max_speed, c.max_yaw_rate)
    old = termios.tcgetattr(sys.stdin)
    total = 0
    with EpisodeWriter(cfg.output, metadata) as writer:
        for ep in range(cfg.episodes):
            _wait_enter(f"episode {ep + 1}/{cfg.episodes}: ready")
            obs, _ = env.reset()
            prev: NavObservation | None = None
            cmd = np.zeros(3)
            pixels, actions, states = [], [], []
            quit_all = False
            tty.setcbreak(sys.stdin.fileno())
            try:
                for _ in range(cfg.max_steps_per_episode):
                    key = _key(0.0)
                    if key == "\x1b":
                        quit_all = True
                        break
                    if key in ("\n", "\r"):
                        break
                    if key == " ":
                        cmd[:] = 0.0
                    elif key in _AXES:
                        axis, sign = _AXES[key]
                        cmd[axis] = np.clip(cmd[axis] + sign * cfg.teleop_step, -limits[axis], limits[axis])
                    pixels.append(obs.rgb)
                    states.append(base_state(obs, prev, cfg.control_dt))
                    actions.append(cmd.copy())
                    prev = obs
                    obs, *_ = env.step(to_twist(cmd, cfg.control_dt))
                    print(
                        f"\rvx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f} steps={len(actions)}", end=""
                    )
            finally:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
                env.stop()
            print()
            if actions:
                writer.write_episode(
                    {
                        "pixels": np.stack(pixels).astype(np.uint8),
                        "action": np.stack(actions).astype(np.float32),
                        "state": np.stack(states).astype(np.float32),
                    }
                )
                total += len(actions)
            if quit_all:
                break
    print(f"wrote {cfg.output} ({total} steps)")
    if cfg.repo_id:
        from qb1.hub.datasets import push_dataset

        # Real-robot recordings can show people and places: never public from this tool.
        push_dataset(cfg.output, cfg.repo_id, private=True, task="Teleoperated navigation on the real robot.")
        print(f"pushed https://huggingface.co/datasets/{cfg.repo_id} (private)")
    return {"steps": total, "output": str(cfg.output)}


def _wm_goal(env: RealNavEnv, cfg: HilConfig) -> dict:
    from qb1.datasets.navigation import to_twist
    from qb1.hub.models import load_world_model
    from qb1.world_models.data import Normalizer
    from qb1.world_models.planner import PlannerConfig, WorldModelPlanner

    model, ckpt = load_world_model(cfg.checkpoint, map_location=cfg.device)
    planner = WorldModelPlanner(model, Normalizer(ckpt["normalizer"]), PlannerConfig(device=cfg.device))
    _wait_enter("place the robot at the GOAL")
    obs, _ = env.reset()
    goal_world = env.world_origin
    planner.set_goal(obs.rgb)
    _wait_enter("place the robot back at the START")
    obs, _ = env.reset()
    # goal pose in the new world frame
    goal = np.linalg.inv(env.world_origin) @ goal_world
    goal_xy, goal_yaw = goal[:2, 3], math.atan2(goal[1, 0], goal[0, 0])
    initial = float(np.linalg.norm(obs.position[:2] - goal_xy))
    executed = planner.config.receding_horizon * planner.frameskip
    queue: list[np.ndarray] = []
    for _ in range(cfg.budget):
        if not queue:
            queue = list(planner.plan(obs.rgb)[:executed])
        obs, *_ = env.step(to_twist(queue.pop(0), cfg.control_dt))
    final = float(np.linalg.norm(obs.position[:2] - goal_xy))
    yaw_err = abs((obs.yaw - goal_yaw + math.pi) % (2 * math.pi) - math.pi)
    result = {"initial_distance_m": initial, "final_distance_m": final, "final_yaw_error_rad": yaw_err}
    print(json.dumps(result, indent=2))
    return result


def _vln(env: RealNavEnv, cfg: HilConfig) -> dict:
    from qb1.vln.agent import AgentConfig, GraphNavAgent
    from qb1.vln.goal_graph import goal_from_category
    from qb1.vln.llm import OpenAICompatibleConfig, OpenAICompatibleModel, RuleBasedModel
    from qb1.vln.perception import GroundedSamConfig, GroundedSamDetector

    obs, _ = env.reset()
    if not obs.depth.any():
        raise SystemExit("VLN needs depth: the configured camera provides RGB only")
    llm = OpenAICompatibleModel(OpenAICompatibleConfig()) if cfg.llm == "openai" else RuleBasedModel()
    agent = GraphNavAgent(GroundedSamDetector(GroundedSamConfig()), llm, AgentConfig())
    agent.reset(goal_from_category(cfg.target))
    steps = 0
    for steps in range(1, env.config.max_steps + 1):  # noqa: B007 - reported below
        action = agent.act(obs)
        obs, done, truncated, _ = env.step(action)
        if action == NavAction.STOP or done or truncated:
            break
    result = {"target": cfg.target, "steps": steps, "stopped": action == NavAction.STOP}
    print(json.dumps(result, indent=2))
    return result


TASKS = {"record": _record, "wm_goal": _wm_goal, "vln": _vln}


@draccus.wrap()
def main(cfg: HilConfig) -> None:
    if cfg.task not in TASKS:
        raise SystemExit(f"unknown task {cfg.task!r}; choose one of {sorted(TASKS)}")
    env = RealNavEnv(cfg.env)
    print(f"connected over {env.profile.name}: twist at {env.rate_hz:.0f} Hz")
    try:
        result = TASKS[cfg.task](env, cfg)
    except KeyboardInterrupt:
        print("\ninterrupted: zero command sent")
        result = {"interrupted": True}
    finally:
        env.close()
        time.sleep(0.05)
    if cfg.report is not None:
        cfg.report.parent.mkdir(parents=True, exist_ok=True)
        cfg.report.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
