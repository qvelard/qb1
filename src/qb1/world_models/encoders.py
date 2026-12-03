"""Image encoders mapping (N, 3, H, W) normalised images to (N, D) embeddings."""

from __future__ import annotations

from torch import Tensor, nn

# ViT sizes (hidden, depth, heads, mlp) from Dosovitskiy et al. 2021 and Touvron et al. 2021.
VIT_SIZES = {
    "tiny": (192, 12, 3, 768),
    "small": (384, 12, 6, 1536),
    "base": (768, 12, 12, 3072),
}


class ViTEncoder(nn.Module):
    """Vision transformer trained from scratch; the embedding is the CLS token of the last layer."""

    def __init__(self, size: str = "tiny", patch_size: int = 14, image_size: int = 224) -> None:
        super().__init__()
        from transformers import ViTConfig, ViTModel

        hidden, depth, heads, mlp = VIT_SIZES[size]
        config = ViTConfig(
            hidden_size=hidden,
            num_hidden_layers=depth,
            num_attention_heads=heads,
            intermediate_size=mlp,
            image_size=image_size,
            patch_size=patch_size,
        )
        self.vit = ViTModel(config, add_pooling_layer=False)
        self.output_dim: int = hidden

    def forward(self, pixels: Tensor) -> Tensor:
        out = self.vit(pixel_values=pixels, interpolate_pos_encoding=True)
        return out.last_hidden_state[:, 0]


class ConvEncoder(nn.Module):
    """Small convolutional encoder, for low-resolution inputs and CPU experiments."""

    def __init__(self, output_dim: int = 192, channels: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 3
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, 4, stride=2, padding=1), nn.GroupNorm(8, c_out), nn.GELU()]
            c_in = c_out
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, output_dim))
        self.output_dim: int = output_dim

    def forward(self, pixels: Tensor) -> Tensor:
        return self.net(pixels)


def build_encoder(
    kind: str, *, size: str, patch_size: int, image_size: int, dim: int
) -> ViTEncoder | ConvEncoder:
    if kind == "vit":
        return ViTEncoder(size=size, patch_size=patch_size, image_size=image_size)
    if kind == "conv":
        return ConvEncoder(output_dim=dim)
    raise ValueError(f"unknown encoder {kind!r}")
