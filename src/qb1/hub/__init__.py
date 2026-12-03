"""Hugging Face Hub integration: datasets as LeRobotDataset, models with model cards.

Requires the ``hub`` extra. ``lerobot`` is only installed on Python >= 3.12; everything that needs it
imports it lazily.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_ORG = "stalium"
_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def is_repo_id(spec: str | Path) -> bool:
    """True when ``spec`` looks like ``owner/name`` and is not an existing local path."""
    s = str(spec)
    return not Path(s).exists() and bool(_REPO_ID.match(s)) and not s.endswith((".h5", ".pt", ".onnx"))


def cache_dir() -> Path:
    """Local cache for Hub artefacts converted to qb1 formats (``$QB1_CACHE``, default ``~/.cache/qb1``)."""
    return Path(os.environ.get("QB1_CACHE", Path.home() / ".cache" / "qb1"))


__all__ = ["DEFAULT_ORG", "cache_dir", "is_repo_id"]
