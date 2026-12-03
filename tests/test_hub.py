"""Hugging Face Hub integration, fully offline (local LeRobotDataset roots, no network)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qb1.datasets.hdf5 import EpisodeReader, EpisodeWriter
from qb1.datasets.navigation import ACTION_NAMES, STATE_NAMES
from qb1.hub import is_repo_id


def test_is_repo_id(tmp_path: Path) -> None:
    assert is_repo_id("stalium/qb1_mujoco_nav_random")
    assert not is_repo_id("data/nav.h5")
    assert not is_repo_id("outputs/wm/last.pt")
    assert not is_repo_id("nav")
    local = tmp_path / "org"
    (local / "name").mkdir(parents=True)
    assert not is_repo_id(local / "name")


def test_fps_from_control_dt() -> None:
    from qb1.hub.datasets import fps_from_control_dt

    assert fps_from_control_dt(0.1) == 10
    assert fps_from_control_dt(0.02) == 50
    with pytest.raises(ValueError):
        fps_from_control_dt(0.3)


def _write_episodes(path: Path, num_episodes: int = 2, steps: int = 12, size: int = 32) -> None:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size]
    with EpisodeWriter(path, {"control_dt": 0.1, "variant": "wheel_leg"}) as writer:
        for _ in range(num_episodes):
            # Smooth images: video coding is lossy, so random noise would not survive the round trip.
            pixels = np.stack(
                [np.stack([xx * 8 + t, yy * 8, np.full_like(xx, 128)], -1) % 256 for t in range(steps)]
            ).astype(np.uint8)
            writer.write_episode(
                {
                    "pixels": pixels,
                    "action": rng.normal(size=(steps, len(ACTION_NAMES))).astype(np.float32),
                    "state": rng.normal(size=(steps, len(STATE_NAMES))).astype(np.float32),
                }
            )


def test_lerobot_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("lerobot")
    from qb1.hub.datasets import ACTION_KEY, IMAGE_KEY, STATE_KEY, hdf5_to_lerobot, lerobot_to_hdf5

    src = tmp_path / "nav.h5"
    _write_episodes(src)
    dataset = hdf5_to_lerobot(src, "local/qb1_test", root=tmp_path / "lerobot")
    assert dataset.fps == 10
    assert dataset.meta.robot_type == "qb1_wheel_leg"
    assert dataset.num_episodes == 2 and dataset.num_frames == 24
    assert dataset.meta.features[STATE_KEY]["names"] == list(STATE_NAMES)
    assert dataset.meta.features[ACTION_KEY]["names"] == list(ACTION_NAMES)
    assert dataset.meta.features[IMAGE_KEY]["dtype"] == "video"

    out = lerobot_to_hdf5("local/qb1_test", tmp_path / "back.h5", root=tmp_path / "lerobot")
    with EpisodeReader(src) as a, EpisodeReader(out) as b:
        np.testing.assert_array_equal(a.lengths, b.lengths)
        assert b.metadata["variant"] == "wheel_leg"
        assert b.metadata["control_dt"] == pytest.approx(0.1)
        for i in range(len(a)):
            ea, eb = a.episode(i), b.episode(i)
            np.testing.assert_allclose(ea["state"], eb["state"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(ea["action"], eb["action"], rtol=0, atol=1e-6)
            assert eb["pixels"].shape == ea["pixels"].shape
            error = np.abs(ea["pixels"].astype(float) - eb["pixels"].astype(float)).mean()
            assert error < 8.0, f"video round trip error {error:.1f}"


def test_resolve_local_path(tmp_path: Path) -> None:
    from qb1.hub.datasets import resolve_dataset

    path = tmp_path / "nav.h5"
    _write_episodes(path, num_episodes=1)
    assert resolve_dataset(path) == path
