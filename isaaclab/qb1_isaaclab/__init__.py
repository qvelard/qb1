"""Register the Isaac Lab tasks. Import this module before ``gym.make``."""

import gymnasium as gym

_TASKS = {
    "Qb1-Velocity-Flat-PointFoot-v0": ("PointFootFlatEnvCfg", "FlatPPORunnerCfg"),
    "Qb1-Velocity-Rough-PointFoot-v0": ("PointFootRoughEnvCfg", "RoughPPORunnerCfg"),
    "Qb1-Velocity-Flat-WheelLeg-v0": ("WheelLegFlatEnvCfg", "FlatPPORunnerCfg"),
}


def register_tasks() -> None:
    """Register the tasks with Gymnasium. Usable as an Isaac Lab ``--external_callback``."""
    for task_id, (env_cfg, runner_cfg) in _TASKS.items():
        if task_id in gym.registry:
            continue
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.env_cfg:{env_cfg}",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents:{runner_cfg}",
            },
        )


register_tasks()
