"""Action-conditioned joint-embedding predictive world model (LeWM).

An encoder maps each frame to an embedding; a causal predictor maps the embeddings of the last
``history_size`` frames and their actions to the embeddings of the following frames. Training minimises
the next-embedding prediction error plus SIGReg on the embeddings. Planning searches action sequences
whose predicted final embedding is closest to the embedding of a goal image.

Actions are grouped by ``frameskip``: one model step covers ``frameskip`` environment steps and its action
is the concatenation of their (normalised) actions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from qb1.world_models.encoders import ConvEncoder, ViTEncoder, build_encoder
from qb1.world_models.modules import MLP, ActionEmbedder, ARPredictor, SIGReg


@dataclass
class WorldModelConfig:
    # encoder
    encoder: str = "vit"  # vit | conv
    encoder_size: str = "tiny"
    patch_size: int = 14
    image_size: int = 224
    embed_dim: int = 192
    projector_hidden_dim: int = 2048
    # dynamics
    history_size: int = 3
    num_preds: int = 1
    frameskip: int = 5
    action_dim: int = 3  # per environment step, before frameskip grouping
    predictor_depth: int = 6
    predictor_heads: int = 16
    predictor_dim_head: int = 64
    predictor_mlp_dim: int = 2048
    predictor_dropout: float = 0.1
    # losses
    sigreg_weight: float = 0.09
    sigreg_knots: int = 17
    sigreg_num_proj: int = 1024
    state_dim: int = 0  # > 0 enables the state probe
    state_probe_weight: float = 0.0
    inverse_dynamics_weight: float = 0.0

    @property
    def model_action_dim(self) -> int:
        return self.action_dim * self.frameskip

    @property
    def num_frames(self) -> int:
        """Frames per training window."""
        return self.history_size + self.num_preds


class JEPA(nn.Module):
    def __init__(self, config: WorldModelConfig) -> None:
        super().__init__()
        c = self.config = config
        self.encoder: ViTEncoder | ConvEncoder = build_encoder(
            c.encoder, size=c.encoder_size, patch_size=c.patch_size, image_size=c.image_size, dim=c.embed_dim
        )
        self.projector = MLP(self.encoder.output_dim, c.projector_hidden_dim, c.embed_dim, batch_norm=True)
        self.action_encoder = ActionEmbedder(c.model_action_dim, c.embed_dim)
        self.predictor = ARPredictor(
            num_frames=c.history_size,
            dim=c.embed_dim,
            depth=c.predictor_depth,
            heads=c.predictor_heads,
            dim_head=c.predictor_dim_head,
            mlp_dim=c.predictor_mlp_dim,
            dropout=c.predictor_dropout,
        )
        self.pred_proj = MLP(c.embed_dim, c.projector_hidden_dim, c.embed_dim, batch_norm=True)
        self.sigreg = SIGReg(knots=c.sigreg_knots, num_proj=c.sigreg_num_proj)
        # Auxiliary heads (generic replacements for task-specific probes).
        self.state_head = (
            MLP(c.embed_dim, 512, c.state_dim) if c.state_dim > 0 and c.state_probe_weight > 0 else None
        )
        self.inverse_dynamics = (
            MLP(2 * c.embed_dim, 512, c.model_action_dim) if c.inverse_dynamics_weight > 0 else None
        )

    # -- model

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) normalised images -> (B, T, D) embeddings."""
        b = pixels.size(0)
        emb = self.projector(self.encoder(rearrange(pixels, "b t ... -> (b t) ...")))
        return rearrange(emb, "(b t) d -> b t d", b=b)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Embeddings and action embeddings (B, T, D) -> predicted next embeddings (B, T, D)."""
        return self.pred_proj(self.predictor(emb, act_emb))

    def rollout(self, context: torch.Tensor, past_actions: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """Predict the embeddings reached by executing ``plan``.

        Args:
            context: (N, h, D) embeddings of the last h frames, h >= 1.
            past_actions: (N, h - 1, A) actions taken between the context frames.
            plan: (N, K, A) actions to evaluate, the first applied at the last context frame.

        Returns:
            (N, K, D) predicted embeddings after each planned action.
        """
        h, horizon = context.size(1), plan.size(1)
        hs = self.config.history_size
        emb, actions = context, torch.cat([past_actions, plan[:, :1]], dim=1)
        for k in range(horizon):
            act_emb = self.action_encoder(actions[:, -hs:])
            pred = self.predict(emb[:, -hs:], act_emb)[:, -1:]
            emb = torch.cat([emb, pred], dim=1)
            if k + 1 < horizon:
                actions = torch.cat([actions, plan[:, k + 1 : k + 2]], dim=1)
        return emb[:, h:]

    # -- training

    def losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """``batch``: pixels (B, T, 3, H, W), action (B, T, A), optional state (B, T, S); T = num_frames."""
        c = self.config
        hs, n = c.history_size, c.num_preds
        action = torch.nan_to_num(batch["action"], 0.0)
        emb = self.encode(batch["pixels"])
        act_emb = self.action_encoder(action)
        pred = self.predict(emb[:, :hs], act_emb[:, :hs])
        out = {
            "pred_loss": (pred - emb[:, n : n + hs]).pow(2).mean(),
            "sigreg_loss": self.sigreg(emb.transpose(0, 1)),
        }
        out["loss"] = out["pred_loss"] + c.sigreg_weight * out["sigreg_loss"]
        if self.state_head is not None and "state" in batch:
            out["state_loss"] = F.mse_loss(self.state_head(emb), batch["state"])
            out["loss"] = out["loss"] + c.state_probe_weight * out["state_loss"]
        if self.inverse_dynamics is not None:
            pairs = torch.cat([emb[:, :-1], emb[:, 1:]], dim=-1)
            out["inverse_dynamics_loss"] = F.mse_loss(self.inverse_dynamics(pairs), action[:, :-1])
            out["loss"] = out["loss"] + c.inverse_dynamics_weight * out["inverse_dynamics_loss"]
        return out


def save_checkpoint(path: str | Path, model: JEPA, normalizer: dict[str, Any], **extra: Any) -> None:
    """Save weights as a state dict next to the config and normalisation statistics (no pickled code)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": asdict(model.config), "state_dict": model.state_dict(), "normalizer": normalizer, **extra},
        path,
    )


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[JEPA, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = JEPA(WorldModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt
