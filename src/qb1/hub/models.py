"""World models and locomotion policies on the Hugging Face Hub.

Published world-model format (no pickled code, loadable without ``torch.load``):

- ``model.safetensors``: the ``JEPA`` state dict;
- ``config.json``: the ``WorldModelConfig`` fields;
- ``normalizer.json``: action and state statistics (``Normalizer.stats``);
- ``README.md``: the model card.

Published locomotion format: ``policy.onnx`` + ``policy.json`` (``LocomotionSpec``) + ``README.md``, the same
files ``qb1-train-locomotion`` exports.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from qb1.hub import is_repo_id
from qb1.hub.cards import locomotion_card, world_model_card

WORLD_MODEL_FILES = ("model.safetensors", "config.json", "normalizer.json")


# -- world models


def save_world_model(
    out_dir: str | Path,
    model: Any,
    normalizer: dict[str, Any],
    *,
    repo_id: str = "local/qb1_world_model",
    datasets: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    demo: bool = False,
) -> Path:
    """Write a JEPA in the published format (``model`` is a ``qb1.world_models.jepa.JEPA``)."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = asdict(model.config)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "normalizer.json").write_text(json.dumps(normalizer, indent=2))
    card = world_model_card(repo_id, config, datasets=datasets, metrics=metrics, demo=demo)
    card.save(str(out / "README.md"))
    return out


def load_world_model(
    spec: str | Path, *, revision: str | None = None, map_location: str = "cpu"
) -> tuple[Any, dict]:
    """Load a world model from a Hub repo id, a published directory or a training checkpoint (``.pt``).

    Returns ``(model, ckpt)`` like ``qb1.world_models.jepa.load_checkpoint``: the model in eval mode and a
    dict with ``config`` and ``normalizer``.
    """
    from safetensors.torch import load_file

    from qb1.world_models.jepa import JEPA, WorldModelConfig, load_checkpoint

    if is_repo_id(spec):
        spec = snapshot_download(
            str(spec), revision=revision, allow_patterns=[*WORLD_MODEL_FILES, "README.md"]
        )
    path = Path(spec)
    if path.is_file():
        return load_checkpoint(path, map_location=map_location)
    config = json.loads((path / "config.json").read_text())
    model = JEPA(WorldModelConfig(**config))
    model.load_state_dict(load_file(str(path / "model.safetensors"), device=map_location))
    normalizer = json.loads((path / "normalizer.json").read_text())
    return model.eval(), {"config": config, "normalizer": normalizer}


def push_world_model(
    checkpoint: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    datasets: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    demo: bool = False,
    staging_dir: str | Path | None = None,
) -> str:
    """Convert a training checkpoint (or published directory) and upload it. Private by default."""
    import tempfile

    model, ckpt = load_world_model(checkpoint)
    with tempfile.TemporaryDirectory() as tmp:
        out = save_world_model(
            staging_dir or tmp,
            model,
            ckpt["normalizer"],
            repo_id=repo_id,
            datasets=datasets,
            metrics=metrics,
            demo=demo,
        )
        return _upload(out, repo_id, private=private, message="Upload qb1 world model")


# -- locomotion policies


def resolve_locomotion_policy(spec: str | Path, *, revision: str | None = None) -> Path:
    """Local path of ``policy.onnx`` for a local file or a Hub repo id (``policy.json`` sits next to it)."""
    if not is_repo_id(spec):
        return Path(spec)
    local = snapshot_download(str(spec), revision=revision, allow_patterns=["policy.onnx", "policy.json"])
    return Path(local) / "policy.onnx"


def push_locomotion_policy(
    onnx_path: str | Path,
    repo_id: str,
    *,
    variant: str,
    private: bool = True,
    metrics: dict[str, Any] | None = None,
    demo: bool = False,
) -> str:
    """Upload ``policy.onnx`` and its ``policy.json`` with a model card. Private by default."""
    import tempfile

    onnx_path = Path(onnx_path)
    spec_path = onnx_path.with_suffix(".json")
    spec = json.loads(spec_path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        shutil.copy(onnx_path, out / "policy.onnx")
        shutil.copy(spec_path, out / "policy.json")
        locomotion_card(repo_id, spec, variant=variant, metrics=metrics, demo=demo).save(
            str(out / "README.md")
        )
        return _upload(out, repo_id, private=private, message="Upload qb1 locomotion policy")


def _upload(folder: Path, repo_id: str, *, private: bool, message: str) -> str:
    api = HfApi()
    api.create_repo(repo_id, private=private, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=folder, repo_type="model", commit_message=message)
    return f"https://huggingface.co/{repo_id}"
