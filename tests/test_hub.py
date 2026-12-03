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


def _small_world_model():  # type: ignore[no-untyped-def]
    from qb1.world_models.jepa import JEPA, WorldModelConfig

    cfg = WorldModelConfig(
        encoder="conv",
        image_size=32,
        embed_dim=32,
        projector_hidden_dim=64,
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=16,
        predictor_mlp_dim=64,
        sigreg_num_proj=16,
    )
    return JEPA(cfg).eval()


def test_world_model_save_load(tmp_path: Path) -> None:
    import torch
    from huggingface_hub import ModelCard

    from qb1.hub.models import load_world_model, save_world_model
    from qb1.world_models.jepa import save_checkpoint

    torch.manual_seed(0)
    model = _small_world_model()
    normalizer = {"action": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}}
    out = save_world_model(
        tmp_path / "published",
        model,
        normalizer,
        repo_id="stalium/qb1_wm_test",
        datasets=["stalium/qb1_mujoco_nav_random"],
        metrics={"success_rate": 0.6},
        demo=True,
    )
    assert {p.name for p in out.iterdir()} == {
        "model.safetensors",
        "config.json",
        "normalizer.json",
        "README.md",
    }

    pixels = torch.rand(2, 3, 3, 32, 32)
    loaded, ckpt = load_world_model(out)
    assert ckpt["normalizer"] == normalizer
    with torch.no_grad():
        torch.testing.assert_close(loaded.encode(pixels), model.encode(pixels))

    save_checkpoint(tmp_path / "last.pt", model, normalizer)
    from_pt, _ = load_world_model(tmp_path / "last.pt")
    with torch.no_grad():
        torch.testing.assert_close(from_pt.encode(pixels), model.encode(pixels))

    card = ModelCard.load(out / "README.md")
    assert card.data.license == "apache-2.0"
    assert "world-model" in card.data.tags
    assert card.data.datasets == ["stalium/qb1_mujoco_nav_random"]
    assert "Demonstration checkpoint" in card.text
    assert "| success_rate | 0.6 |" in card.text


def test_locomotion_card() -> None:
    from qb1.hub.cards import locomotion_card

    spec = {"joint_names": [f"j{i}" for i in range(12)], "num_leg_joints": 12, "control_dt": 0.02}
    card = locomotion_card("stalium/qb1_locomotion_point_foot", spec, variant="point_foot")
    assert "locomotion" in card.data.tags and card.data.library_name == "onnx"
    assert "(45 values)" in card.text


def test_resolve_local_policy(tmp_path: Path) -> None:
    from qb1.hub.models import resolve_locomotion_policy

    path = tmp_path / "policy.onnx"
    assert resolve_locomotion_policy(path) == path
    assert resolve_locomotion_policy("outputs/x/policy.onnx") == Path("outputs/x/policy.onnx")
