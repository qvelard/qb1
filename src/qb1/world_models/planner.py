"""Goal-conditioned model-predictive control with a latent world model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from qb1.world_models.data import Normalizer, preprocess_pixels
from qb1.world_models.jepa import JEPA
from qb1.world_models.planning import CEMConfig, GradientConfig, PlanResult, cem, gradient_descent


@dataclass
class PlannerConfig:
    solver: str = "cem"  # cem | gradient
    horizon: int = 5  # model steps (each covers ``frameskip`` environment steps)
    receding_horizon: int = 5  # model steps executed before replanning
    cem: CEMConfig = field(default_factory=CEMConfig)
    gradient: GradientConfig = field(default_factory=GradientConfig)
    action_low: list[float] | None = None  # raw action bounds applied to the executed plan
    action_high: list[float] | None = None
    device: str = "cpu"


class WorldModelPlanner:
    """Plans raw environment actions that drive the current image toward a goal image."""

    def __init__(self, model: JEPA, normalizer: Normalizer, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()
        self.model = model.eval().to(self.config.device)
        self.normalizer = normalizer
        self.frameskip = model.config.frameskip
        self._goal: torch.Tensor | None = None
        self._previous: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return torch.device(self.config.device)

    def _embed(self, pixels: np.ndarray) -> torch.Tensor:
        """uint8 (T, H, W, 3) -> (1, T, D)."""
        x = preprocess_pixels(pixels, self.model.config.image_size)[None].to(self.device)
        with torch.no_grad():
            return self.model.encode(x)

    def set_goal(self, goal_rgb: np.ndarray) -> None:
        self._goal = self._embed(goal_rgb[None])[:, -1]
        self._previous = None

    def cost(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """Squared distance of the final predicted embedding to the goal: (B, S, K, A) -> (B, S)."""
        assert self._goal is not None, "call set_goal first"
        b, s = candidates.shape[:2]
        flat = candidates.reshape(b * s, *candidates.shape[2:])
        ctx = context.expand(b * s, -1, -1)
        past = flat.new_zeros(b * s, ctx.size(1) - 1, flat.size(-1))
        final = self.model.rollout(ctx, past, flat)[:, -1]
        return (final - self._goal).pow(2).sum(-1).reshape(b, s)

    def plan(self, rgb: np.ndarray) -> np.ndarray:
        """Plan from the current image; returns raw actions (horizon * frameskip, action_dim)."""
        c = self.config
        context = self._embed(rgb[None])
        model_action_dim = self.model.config.model_action_dim
        kwargs = {
            "batch": 1,
            "horizon": c.horizon,
            "action_dim": model_action_dim,
            "init": self._previous,
            "device": self.device,
        }
        result: PlanResult
        if c.solver == "cem":
            result = cem(lambda a: self.cost(context, a), config=c.cem, **kwargs)  # type: ignore[arg-type]
        elif c.solver == "gradient":
            result = gradient_descent(lambda a: self.cost(context, a), config=c.gradient, **kwargs)  # type: ignore[arg-type]
        else:
            raise ValueError(f"unknown solver {c.solver!r}")
        # Warm start the next solve with the unexecuted tail of this plan.
        self._previous = result.actions[:, c.receding_horizon :]
        raw = self.normalizer.ungroup_actions(result.actions[0].cpu(), self.frameskip).numpy()
        if c.action_low is not None and c.action_high is not None:
            raw = np.clip(raw, c.action_low, c.action_high)
        return raw
