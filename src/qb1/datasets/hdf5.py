"""Episode storage in a single HDF5 file.

Layout (compatible with stable-worldmodel's HDF5 format): one dataset per column with all steps of all
episodes concatenated along the first axis, plus ``ep_len`` (int32) and ``ep_offset`` (int64) indexing the
episodes. Image columns are uint8 (N, H, W, 3). File attributes hold free-form metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np

_INDEX = ("ep_len", "ep_offset")


class EpisodeWriter:
    def __init__(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = h5py.File(self.path, "a")
        for key in _INDEX:
            if key not in self._f:
                dtype = np.int32 if key == "ep_len" else np.int64
                self._f.create_dataset(key, shape=(0,), maxshape=(None,), dtype=dtype)
        for k, v in (metadata or {}).items():
            self._f.attrs[k] = v
        self._ptr = int(self._f["ep_len"][:].sum())

    def write_episode(self, columns: Mapping[str, np.ndarray]) -> None:
        lengths = {len(v) for v in columns.values()}
        if len(lengths) != 1:
            raise ValueError(f"columns have different lengths: { {k: len(v) for k, v in columns.items()} }")
        n = lengths.pop()
        if n == 0:
            return
        for key, value in columns.items():
            arr = np.asarray(value)
            if key not in self._f:
                is_image = arr.dtype == np.uint8 and arr.ndim == 4
                self._f.create_dataset(
                    key,
                    shape=(0, *arr.shape[1:]),
                    maxshape=(None, *arr.shape[1:]),
                    dtype=arr.dtype,
                    chunks=(1, *arr.shape[1:]) if is_image else True,
                    compression="lzf" if is_image else None,
                )
            ds = self._f[key]
            ds.resize(self._ptr + n, axis=0)
            ds[self._ptr : self._ptr + n] = arr
        e = self._f["ep_len"].shape[0]
        for key, entry in (("ep_len", n), ("ep_offset", self._ptr)):
            self._f[key].resize(e + 1, axis=0)
            self._f[key][e] = entry
        self._ptr += n
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> EpisodeWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class EpisodeReader:
    def __init__(self, path: str | Path) -> None:
        self._f = h5py.File(path, "r")
        self.lengths = self._f["ep_len"][:].astype(int)
        self.offsets = self._f["ep_offset"][:].astype(int)
        self.columns = [k for k in self._f if k not in _INDEX]
        self.metadata = dict(self._f.attrs)

    def __len__(self) -> int:
        return len(self.lengths)

    def column(self, key: str) -> h5py.Dataset:
        return self._f[key]

    def episode(self, i: int, keys: list[str] | None = None) -> dict[str, np.ndarray]:
        s, n = self.offsets[i], self.lengths[i]
        return {k: self._f[k][s : s + n] for k in keys or self.columns}

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> EpisodeReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
