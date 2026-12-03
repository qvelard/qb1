"""PPO training with ``rsl_rl`` on the MuJoCo task, using the Isaac Lab flat-terrain hyper-parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from qb1.locomotion.mujoco_env import LocomotionEnvConfig, MujocoLocomotionEnv


@dataclass
class PPOConfig:
    num_steps_per_env: int = 24
    max_iterations: int = 300
    save_interval: int = 50
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    init_noise_std: float = 1.0
    learning_rate: float = 1.0e-3
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    entropy_coef: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    clip_param: float = 0.2
    max_grad_norm: float = 1.0


@dataclass
class TrainLocomotionConfig:
    env: LocomotionEnvConfig = field(default_factory=LocomotionEnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    output_dir: Path = Path("outputs/locomotion")
    device: str = "cpu"


def rsl_rl_config(cfg: PPOConfig) -> dict:
    """Runner configuration in the ``rsl_rl`` >= 5 format.

    The actor sees the ``policy`` group; the critic also sees ``privileged``.
    """
    mlp = {
        "class_name": "MLPModel",
        "hidden_dims": list(cfg.hidden_dims),
        "activation": "elu",
        "obs_normalization": False,
    }
    return {
        "num_steps_per_env": cfg.num_steps_per_env,
        "save_interval": cfg.save_interval,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
        "actor": mlp
        | {"distribution_cfg": {"class_name": "GaussianDistribution", "init_std": cfg.init_noise_std}},
        "critic": dict(mlp),
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": cfg.clip_param,
            "entropy_coef": cfg.entropy_coef,
            "num_learning_epochs": cfg.num_learning_epochs,
            "num_mini_batches": cfg.num_mini_batches,
            "learning_rate": cfg.learning_rate,
            "schedule": "adaptive",
            "gamma": cfg.gamma,
            "lam": cfg.lam,
            "desired_kl": cfg.desired_kl,
            "max_grad_norm": cfg.max_grad_norm,
        },
        "logger": "tensorboard",
    }


def train(cfg: TrainLocomotionConfig) -> Path:
    """Train, then export ``policy.onnx`` and its ``policy.json`` spec. Returns the run directory."""
    from rsl_rl.runners import OnPolicyRunner

    env = MujocoLocomotionEnv(cfg.env, device=cfg.device)
    run_dir = cfg.output_dir / cfg.env.variant
    run_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, rsl_rl_config(cfg.ppo), log_dir=str(run_dir), device=cfg.device)
    runner.learn(num_learning_iterations=cfg.ppo.max_iterations, init_at_random_ep_len=True)
    runner.save(str(run_dir / "model_final.pt"))
    runner.export_policy_to_onnx(str(run_dir), filename="policy.onnx")
    env.spec.save(run_dir / "policy.json")
    return run_dir
