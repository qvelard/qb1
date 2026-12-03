"""Training windows for the world model, read from an HDF5 episode file (:mod:`qb1.datasets.hdf5`)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from qb1.datasets.hdf5 import EpisodeReader

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_pixels(pixels: np.ndarray | torch.Tensor, image_size: int) -> torch.Tensor:
    """uint8 (..., H, W, 3) -> float (..., 3, image_size, image_size), ImageNet-normalised."""
    x = torch.as_tensor(pixels)
    lead = x.shape[:-3]
    x = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-2:] != (image_size, image_size):
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", antialias=True)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).reshape(*lead, 3, image_size, image_size)


class Normalizer:
    """Per-column z-score statistics, serialisable as plain lists."""

    def __init__(self, stats: dict[str, dict[str, list[float]]]) -> None:
        self.stats = stats
        self._t = {
            k: (torch.tensor(v["mean"]), torch.tensor(v["std"]).clamp_min(1e-6)) for k, v in stats.items()
        }

    @classmethod
    def fit(cls, reader: EpisodeReader, keys: list[str]) -> Normalizer:
        stats = {}
        for k in keys:
            data = np.asarray(reader.column(k)[:], dtype=np.float64)
            data = data[~np.isnan(data).any(axis=1)]
            stats[k] = {"mean": data.mean(0).tolist(), "std": data.std(0).tolist()}
        return cls(stats)

    def normalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._t[key]
        return (x - mean.to(x)) / std.to(x)

    def denormalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._t[key]
        return x * std.to(x) + mean.to(x)

    def group_actions(self, actions: torch.Tensor, frameskip: int) -> torch.Tensor:
        """Raw (..., K * frameskip, A) -> normalised, grouped (..., K, frameskip * A)."""
        x = self.normalize("action", actions)
        return x.reshape(*x.shape[:-2], x.shape[-2] // frameskip, frameskip * x.shape[-1])

    def ungroup_actions(self, actions: torch.Tensor, frameskip: int) -> torch.Tensor:
        """Inverse of :meth:`group_actions`."""
        x = actions.reshape(*actions.shape[:-2], actions.shape[-2] * frameskip, -1)
        return self.denormalize("action", x)


class TrajectoryWindows(Dataset):
    """Windows of ``num_frames`` frames spaced ``frameskip`` steps apart.

    Each frame comes with the ``frameskip`` actions executed after it (concatenated) and, if present, its
    normalised state. Windows never cross episode boundaries.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        num_frames: int,
        frameskip: int,
        image_size: int,
        normalizer: Normalizer | None = None,
        state_key: str | None = "state",
    ) -> None:
        self.reader = EpisodeReader(path)
        self.num_frames, self.frameskip, self.image_size = num_frames, frameskip, image_size
        self.state_key = state_key if state_key in self.reader.columns else None
        keys = ["action"] + ([self.state_key] if self.state_key else [])
        self.normalizer = normalizer or Normalizer.fit(self.reader, keys)
        span = num_frames * frameskip
        self.index = [
            (int(off) + s, i)
            for i, (off, n) in enumerate(zip(self.reader.offsets, self.reader.lengths, strict=True))
            for s in range(n - span + 1)
        ]
        # Low-dimensional columns are small: keep them in memory. Pixels are read lazily, and the file is
        # reopened in each worker process because HDF5 handles must not cross a fork.
        self._action = torch.as_tensor(self.reader.column("action")[:], dtype=torch.float32)
        self._state = (
            torch.as_tensor(self.reader.column(self.state_key)[:], dtype=torch.float32)
            if self.state_key
            else None
        )
        self.path = Path(path)
        self.reader.close()
        self._pixels: h5py.Dataset | None = None

    @property
    def action_dim(self) -> int:
        return int(self._action.shape[1])

    @property
    def state_dim(self) -> int:
        return 0 if self._state is None else int(self._state.shape[1])

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        start, _ = self.index[i]
        fs, t = self.frameskip, self.num_frames
        frames = np.arange(t) * fs + start
        if self._pixels is None:
            self._pixels = h5py.File(self.path, "r")["pixels"]
        pixels = self._pixels[start : start + t * fs : fs]
        actions = self._action[start : start + t * fs]
        item = {
            "pixels": preprocess_pixels(pixels, self.image_size),
            "action": self.normalizer.group_actions(actions, fs),
        }
        if self._state is not None:
            item["state"] = self.normalizer.normalize(self.state_key, self._state[frames])  # type: ignore[arg-type]
        return item
