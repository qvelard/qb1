"""Model cards for qb1 artefacts on the Hugging Face Hub."""

from __future__ import annotations

from typing import Any

from huggingface_hub import ModelCard, ModelCardData

REPO_URL = "https://github.com/qvelard/qb1"
BASE_TAGS = ["qb1", "quadruped", "robotics"]

_WM_TEMPLATE = """---
{card_data}
---

# {title}

Latent world model for the qb1 quadruped: a joint-embedding predictive architecture (JEPA) trained from
pixels with next-embedding prediction and the SIGReg regulariser (LeWorldModel), used for goal-image
planning with CEM or gradient descent. Code: [qb1]({repo_url}).

{warning}

## Model

| | |
|---|---|
| Encoder | `{encoder}` ({image_size}×{image_size} input) |
| Embedding | {embed_dim} |
| History / predictions | {history_size} / {num_preds} |
| Frameskip | {frameskip} (action dim {action_dim} per environment step) |
| Predictor | depth {predictor_depth}, {predictor_heads} heads |

## Training data

{datasets_md}

## Results

{metrics_md}

## Usage

```bash
pip install "qb1[wm,hub] @ git+{repo_url}"
qb1-plan-wm --checkpoint={repo_id} --planner.solver=cem
```

```python
from qb1.hub.models import load_world_model

model, ckpt = load_world_model("{repo_id}")   # JEPA in eval mode, plus config and normalisation stats
```

Files: `model.safetensors` (weights), `config.json` (`WorldModelConfig`), `normalizer.json` (action and
state statistics).

## Limitations

Trained in simulation only. Not evaluated on the real robot.
"""

_LOCO_TEMPLATE = """---
{card_data}
---

# {title}

Velocity-tracking locomotion policy for the qb1 quadruped ({variant} variant), trained with PPO and
exported to ONNX. Code: [qb1]({repo_url}).

{warning}

## Interface

`policy.json` holds the observation/action contract (`LocomotionSpec`): joint order, default pose, PD
gains, action scales and control period ({control_dt} s). Observation: base angular velocity, projected
gravity, velocity command, leg joint positions relative to the default pose, joint velocities and the
previous action ({num_obs} values). Action: {num_joints} values.

## Results

{metrics_md}

## Usage

```bash
pip install "qb1[locomotion,hub] @ git+{repo_url}"
qb1-play-locomotion --policy={repo_id} --variant={variant}
```

## Limitations

Trained in simulation only. Read the safety guide in the qb1 repository before running it on hardware.
"""


def _md_list(items: list[str] | None, kind: str) -> str:
    if not items:
        return "Not specified."
    base = "https://huggingface.co/datasets/" if kind == "dataset" else "https://huggingface.co/"
    return "\n".join(f"- [`{i}`]({base}{i})" if "/" in i else f"- {i}" for i in items)


def _md_metrics(metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return "Not evaluated yet."
    rows = "\n".join(
        f"| {k} | {v:.4g} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in metrics.items()
    )
    return f"| Metric | Value |\n|---|---|\n{rows}"


def _warning(demo: bool) -> str:
    return (
        "> ⚠️ **Demonstration checkpoint.** Small model and dataset, trained on CPU to exercise the pipeline. "
        "Do not use it as a baseline."
        if demo
        else ""
    )


def world_model_card(
    repo_id: str,
    config: dict[str, Any],
    *,
    datasets: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    demo: bool = False,
    license: str = "apache-2.0",
) -> ModelCard:
    data = ModelCardData(
        license=license,
        library_name="pytorch",
        tags=[*BASE_TAGS, "world-model", "jepa", "model-predictive-control"],
        datasets=[d for d in datasets or [] if "/" in d] or None,
        pipeline_tag="robotics",
    )
    text = _WM_TEMPLATE.format(
        card_data=data.to_yaml(),
        title=repo_id.split("/")[-1],
        repo_id=repo_id,
        repo_url=REPO_URL,
        warning=_warning(demo),
        datasets_md=_md_list(datasets, "dataset"),
        metrics_md=_md_metrics(metrics),
        **{
            k: config[k]
            for k in (
                "encoder",
                "image_size",
                "embed_dim",
                "history_size",
                "num_preds",
                "frameskip",
                "action_dim",
                "predictor_depth",
                "predictor_heads",
            )
        },
    )
    return ModelCard(text)


def locomotion_card(
    repo_id: str,
    spec: dict[str, Any],
    *,
    variant: str,
    metrics: dict[str, Any] | None = None,
    demo: bool = False,
    license: str = "apache-2.0",
) -> ModelCard:
    num_joints = len(spec["joint_names"])
    num_leg = int(spec.get("num_leg_joints", 12))
    data = ModelCardData(
        license=license,
        library_name="onnx",
        tags=[*BASE_TAGS, "locomotion", "reinforcement-learning", "ppo", variant.replace("_", "-")],
        pipeline_tag="robotics",
    )
    text = _LOCO_TEMPLATE.format(
        card_data=data.to_yaml(),
        title=repo_id.split("/")[-1],
        repo_id=repo_id,
        repo_url=REPO_URL,
        warning=_warning(demo),
        variant=variant,
        control_dt=spec.get("control_dt"),
        num_obs=9 + num_leg + 2 * num_joints,
        num_joints=num_joints,
        metrics_md=_md_metrics(metrics),
    )
    return ModelCard(text)
