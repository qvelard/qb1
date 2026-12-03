"""Navigation episodes as ``LeRobotDataset`` on the Hugging Face Hub.

The Hub copy is the published, shareable form (video-compressed images, Parquet tables, dataset card,
readable by LeRobot and stable-worldmodel). The HDF5 file stays the local training cache: world-model
training samples random windows and is faster on decoded, chunked arrays than on video.

Feature mapping (the order of the vectors is the public contract in ``docs/source/dataset_schema.mdx``):

=========================== ================================== =========================
HDF5 column                 LeRobotDataset feature             shape
=========================== ================================== =========================
``pixels``                  ``observation.images.front``       (H, W, 3), video
``state``                   ``observation.state``              (7,) ``STATE_NAMES``
``action``                  ``action``                         (3,) ``ACTION_NAMES``
=========================== ================================== =========================
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from qb1.datasets.hdf5 import EpisodeReader, EpisodeWriter
from qb1.datasets.navigation import ACTION_NAMES, STATE_NAMES
from qb1.hub import cache_dir, is_repo_id

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

IMAGE_KEY = "observation.images.front"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
DEFAULT_TASK = "Explore the scene with smoothed random body twists."
DEFAULT_TAGS = ["qb1", "quadruped", "navigation", "world-model", "simulation"]


def nav_features(image_shape: tuple[int, int, int]) -> dict[str, dict[str, Any]]:
    """LeRobot ``features`` for navigation episodes with a front camera of shape (H, W, 3)."""
    return {
        IMAGE_KEY: {"dtype": "video", "shape": tuple(image_shape), "names": ["height", "width", "channels"]},
        STATE_KEY: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
        ACTION_KEY: {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)},
    }


def fps_from_control_dt(control_dt: float) -> int:
    fps = round(1.0 / control_dt)
    if abs(fps * control_dt - 1.0) > 1e-6:
        raise ValueError(f"control_dt={control_dt} s does not give an integer frame rate")
    return fps


def _require_lerobot() -> type[LeRobotDataset]:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("LeRobotDataset support needs Python >= 3.12 and `pip install 'qb1[hub]'`") from e
    return LeRobotDataset


def hdf5_to_lerobot(
    h5_path: str | Path,
    repo_id: str,
    *,
    root: str | Path | None = None,
    task: str = DEFAULT_TASK,
    robot_type: str | None = None,
) -> LeRobotDataset:
    """Convert a qb1 HDF5 navigation file to a finalised local ``LeRobotDataset``."""
    LeRobotDataset = _require_lerobot()
    with EpisodeReader(h5_path) as reader:
        meta = reader.metadata
        fps = fps_from_control_dt(float(meta.get("control_dt", 0.1)))
        variant = str(meta.get("variant", "point_foot"))
        h, w, c = (int(s) for s in reader.column("pixels").shape[1:])
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            features=nav_features((h, w, c)),
            root=root,
            robot_type=robot_type or f"qb1_{variant}",
        )
        for i in range(len(reader.lengths)):
            ep = reader.episode(i)
            for t in range(len(ep["action"])):
                dataset.add_frame(
                    {
                        IMAGE_KEY: ep["pixels"][t],
                        STATE_KEY: ep["state"][t].astype(np.float32),
                        ACTION_KEY: ep["action"][t].astype(np.float32),
                        "task": task,
                    }
                )
            dataset.save_episode()
    dataset.finalize()
    return dataset


def lerobot_to_hdf5(
    repo_id: str,
    out_path: str | Path,
    *,
    root: str | Path | None = None,
    revision: str | None = None,
) -> Path:
    """Download (or open) a navigation ``LeRobotDataset`` and write it as a qb1 HDF5 file."""
    LeRobotDataset = _require_lerobot()
    dataset = LeRobotDataset(repo_id, root=root, revision=revision, return_uint8=True)
    out_path = Path(out_path)
    metadata = {
        "action_names": list(ACTION_NAMES),
        "state_names": list(STATE_NAMES),
        "control_dt": 1.0 / dataset.fps,
        "variant": str(dataset.meta.robot_type or "qb1_point_foot").removeprefix("qb1_"),
        "source": repo_id,
    }
    episode_index = np.asarray(dataset.hf_dataset["episode_index"])
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with EpisodeWriter(tmp, metadata) as writer:
        for ep in np.unique(episode_index):
            frames = [dataset[int(i)] for i in np.flatnonzero(episode_index == ep)]
            writer.write_episode(
                {
                    "pixels": np.stack([f[IMAGE_KEY].permute(1, 2, 0).numpy() for f in frames]).astype(
                        np.uint8
                    ),
                    "action": np.stack([f[ACTION_KEY].numpy() for f in frames]).astype(np.float32),
                    "state": np.stack([f[STATE_KEY].numpy() for f in frames]).astype(np.float32),
                }
            )
    tmp.replace(out_path)
    return out_path


def resolve_dataset(spec: str | Path, *, revision: str | None = None) -> Path:
    """Return a local HDF5 path for ``spec``: a local file, or a Hub repo id converted once and cached."""
    if not is_repo_id(spec):
        return Path(spec)
    out = cache_dir() / "datasets" / f"{str(spec).replace('/', '--')}{'@' + revision if revision else ''}.h5"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {spec} and converting it to {out}")
        lerobot_to_hdf5(str(spec), out, revision=revision)
    return out


def push_dataset(
    h5_path: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    tags: list[str] | None = None,
    root: str | Path | None = None,
    task: str = DEFAULT_TASK,
) -> LeRobotDataset:
    """Convert ``h5_path`` and push it to ``repo_id``. Private by default."""
    dataset = hdf5_to_lerobot(h5_path, repo_id, root=root, task=task)
    dataset.push_to_hub(private=private, tags=tags or DEFAULT_TAGS, license="apache-2.0")
    return dataset
