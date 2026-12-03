"""Building blocks of the latent world model.

Ported from LeWM (Maes et al., 2026; MIT licence, see THIRD_PARTY_NOTICES.md): SIGReg, the AdaLN-zero
conditioned transformer predictor and the action embedder.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regulariser.

    Projects embeddings on random unit directions and penalises, per direction, the Epps-Pulley distance
    between the empirical characteristic function and that of a standard normal. Driving it to zero pushes
    the embedding distribution toward an isotropic Gaussian, which prevents representation collapse
    without a target encoder or stop-gradient.
    """

    def __init__(self, knots: int = 17, num_proj: int = 1024) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """``proj``: (T, B, D) embeddings; the statistic is computed over B and averaged over T."""
        a = torch.randn(proj.size(-1), self.num_proj, device=proj.device, dtype=proj.dtype)
        a = a / a.norm(p=2, dim=0)
        x_t = (proj @ a).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        inner = dim_head * heads
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out: nn.Module = (
            nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))
            if not (heads == 1 and dim_head == dim)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        x = self.norm(x)
        q, k, v = (
            rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in self.to_qkv(x).chunk(3, dim=-1)
        )
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=causal
        )
        return self.to_out(rearrange(out, "b h t d -> b t (h d)"))


class ConditionalBlock(nn.Module):
    """Transformer block conditioned on a per-timestep vector through AdaLN-zero modulation."""

    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        out = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.modulation = nn.Sequential(nn.SiLU(), out)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(c).chunk(6, dim=-1)
        x = x + gate_a * self.attn(_modulate(self.norm1(x), shift_a, scale_a))
        return x + gate_m * self.mlp(_modulate(self.norm2(x), shift_m, scale_m))


class ARPredictor(nn.Module):
    """Causal transformer predicting the next embedding from past embeddings and action embeddings."""

    def __init__(
        self,
        *,
        num_frames: int,
        dim: int,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, dim))
        self.layers = nn.ModuleList(
            ConditionalBlock(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """``x``: (B, T, D) embeddings, ``c``: (B, T, D) action embeddings, T <= num_frames."""
        x = x + self.pos_embedding[:, : x.size(1)]
        for block in self.layers:
            x = block(x, c)
        return self.norm(x)


class ActionEmbedder(nn.Module):
    """Per-timestep action embedding (pointwise convolution followed by an MLP)."""

    def __init__(self, input_dim: int, emb_dim: int, smoothed_dim: int | None = None, mlp_scale: int = 4):
        super().__init__()
        smoothed_dim = smoothed_dim or input_dim
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim), nn.SiLU(), nn.Linear(mlp_scale * emb_dim, emb_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, T, input_dim) -> (B, T, emb_dim)."""
        x = self.patch_embed(x.float().transpose(1, 2)).transpose(1, 2)
        return self.embed(x)


class MLP(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int | None = None, batch_norm: bool = False
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim) if batch_norm else nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accepts (N, D) or (B, T, D)."""
        if x.ndim == 3:
            b = x.size(0)
            return rearrange(self.net(rearrange(x, "b t d -> (b t) d")), "(b t) d -> b t d", b=b)
        return self.net(x)
