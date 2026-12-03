"""Publish a qb1 artefact on the Hugging Face Hub (private by default) and add it to the qb1 Collection.

Examples:
    qb1-push --kind=dataset --path=data/nav.h5 --repo_id=stalium/qb1_mujoco_nav_random
    qb1-push --kind=world_model --path=outputs/wm/last.pt --repo_id=stalium/qb1_wm_conv64_mujoco_nav \
             --datasets='[stalium/qb1_mujoco_nav_random]' --metrics_json=outputs/wm/eval_cem.json
    qb1-push --kind=locomotion --path=outputs/locomotion/point_foot/policy.onnx \
             --repo_id=stalium/qb1_locomotion_point_foot --variant=point_foot
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import draccus


@dataclass
class PushConfig:
    kind: str = "dataset"  # dataset | world_model | locomotion
    path: Path = Path("data/nav.h5")
    repo_id: str = ""
    private: bool = True
    variant: str = "point_foot"  # locomotion only
    datasets: list[str] = field(default_factory=list)  # training datasets, linked from the model card
    metrics_json: Path | None = None  # JSON with a "summary" dict (qb1-plan-wm output) or a flat dict
    demo: bool = False  # mark the model card as a demonstration checkpoint
    collection: bool = True  # add the artefact to the qb1 Collection of the repo's namespace


def _metrics(path: Path | None) -> dict | None:
    if path is None:
        return None
    data = json.loads(Path(path).read_text())
    return data.get("summary", data)


@draccus.wrap()
def main(cfg: PushConfig) -> None:
    if "/" not in cfg.repo_id:
        raise ValueError("--repo_id=<org>/<name> is required")
    if cfg.kind == "dataset":
        from qb1.hub.datasets import push_dataset

        push_dataset(cfg.path, cfg.repo_id, private=cfg.private)
        url, item_type = f"https://huggingface.co/datasets/{cfg.repo_id}", "dataset"
    elif cfg.kind == "world_model":
        from qb1.hub.models import push_world_model

        url = push_world_model(
            cfg.path,
            cfg.repo_id,
            private=cfg.private,
            datasets=cfg.datasets,
            metrics=_metrics(cfg.metrics_json),
            demo=cfg.demo,
        )
        item_type = "model"
    elif cfg.kind == "locomotion":
        from qb1.hub.models import push_locomotion_policy

        url = push_locomotion_policy(
            cfg.path,
            cfg.repo_id,
            variant=cfg.variant,
            private=cfg.private,
            metrics=_metrics(cfg.metrics_json),
            demo=cfg.demo,
        )
        item_type = "model"
    else:
        raise ValueError(f"unknown kind {cfg.kind!r}")
    print(f"pushed {url} (private={cfg.private})")
    if cfg.collection:
        from qb1.hub.collection import ensure_collection

        slug = ensure_collection([(cfg.repo_id, item_type)], namespace=cfg.repo_id.split("/")[0])
        print(f"collection https://huggingface.co/collections/{slug}")


if __name__ == "__main__":
    main()
