"""Action-sequence optimisation against a world-model cost: cross-entropy method and gradient descent.

Both solvers follow stable-worldmodel's ``CEMSolver`` and ``GradientSolver`` (MIT licence): they optimise
a (B, K, A) plan for B independent problems, evaluating S candidates per problem with a cost function
mapping (B, S, K, A) candidates to (B, S) costs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

CostFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class CEMConfig:
    num_samples: int = 300
    num_iterations: int = 30
    topk: int = 30
    init_std: float = 1.0
    seed: int = 0


@dataclass
class GradientConfig:
    num_samples: int = 100
    num_iterations: int = 30
    lr: float = 0.1
    init_std: float = 1.0
    action_noise: float = 0.0
    grad_clip: float | None = None
    seed: int = 0


@dataclass
class PlanResult:
    actions: torch.Tensor  # (B, K, A)
    cost: torch.Tensor  # (B,)


def _initial_mean(
    batch: int, horizon: int, action_dim: int, init: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    """Warm start: ``init`` (B, k <= K, A) padded with zeros to the horizon."""
    mean = torch.zeros(batch, horizon, action_dim, device=device)
    if init is not None:
        k = min(horizon, init.size(1))
        mean[:, :k] = init[:, :k].to(device)
    return mean


@torch.no_grad()
def cem(
    cost_fn: CostFn,
    *,
    batch: int,
    horizon: int,
    action_dim: int,
    config: CEMConfig | None = None,
    init: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> PlanResult:
    c = config or CEMConfig()
    device = torch.device(device)
    gen = torch.Generator(device=device).manual_seed(c.seed)
    mean = _initial_mean(batch, horizon, action_dim, init, device)
    std = torch.full_like(mean, c.init_std)
    rows = torch.arange(batch, device=device)[:, None]
    elite_cost = torch.zeros(batch, device=device)
    for _ in range(c.num_iterations):
        noise = torch.randn(batch, c.num_samples, horizon, action_dim, generator=gen, device=device)
        candidates = noise * std[:, None] + mean[:, None]
        candidates[:, 0] = mean  # always re-evaluate the current mean
        costs = cost_fn(candidates)
        top_cost, top_idx = torch.topk(costs, k=c.topk, dim=1, largest=False)
        elites = candidates[rows, top_idx]
        mean, std = elites.mean(dim=1), elites.std(dim=1, correction=0)
        elite_cost = top_cost.mean(dim=1)
    return PlanResult(actions=mean, cost=elite_cost)


def gradient_descent(
    cost_fn: CostFn,
    *,
    batch: int,
    horizon: int,
    action_dim: int,
    config: GradientConfig | None = None,
    init: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> PlanResult:
    """Optimise ``num_samples`` perturbed copies of the initial plan with AdamW and keep the best."""
    c = config or GradientConfig()
    device = torch.device(device)
    gen = torch.Generator(device=device).manual_seed(c.seed)
    mean = _initial_mean(batch, horizon, action_dim, init, device)
    plans = mean[:, None].repeat(1, c.num_samples, 1, 1)
    plans[:, 1:] += c.init_std * torch.randn(plans[:, 1:].shape, generator=gen, device=device)
    plans.requires_grad_(True)
    optim = torch.optim.AdamW([plans], lr=c.lr)
    for _ in range(c.num_iterations):
        cost = cost_fn(plans).sum()
        optim.zero_grad(set_to_none=True)
        cost.backward()
        if c.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_([plans], c.grad_clip)
        optim.step()
        if c.action_noise > 0:
            with torch.no_grad():
                plans += c.action_noise * torch.randn(plans.shape, generator=gen, device=device)
    with torch.no_grad():
        final = cost_fn(plans)
        best = final.argmin(dim=1)
        rows = torch.arange(batch, device=device)
        return PlanResult(actions=plans[rows, best].detach(), cost=final[rows, best])
