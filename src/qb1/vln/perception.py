"""2D instance detection behind a common interface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from qb1.envs.nav_env import NavObservation


@dataclass
class Detection:
    label: str
    mask: np.ndarray  # (H, W) bool
    score: float
    instance_id: int | None = None  # ground-truth id when available


class Detector(Protocol):
    def __call__(self, obs: NavObservation, vocabulary: list[str]) -> list[Detection]: ...


class OracleDetector:
    """Ground-truth instances from the simulator segmentation buffer.

    ``category_of`` maps an instance id to its category (e.g. ``MujocoNavEnv.category_of``).
    """

    def __init__(self, category_of: Callable[[int], str | None], min_pixels: int = 200) -> None:
        self.category_of = category_of
        self.min_pixels = min_pixels

    def __call__(self, obs: NavObservation, vocabulary: list[str]) -> list[Detection]:
        if obs.semantic is None:
            raise ValueError("observation has no semantic buffer")
        out = []
        for inst in np.unique(obs.semantic):
            if inst < 0:
                continue
            mask = obs.semantic == inst
            label = self.category_of(int(inst))
            if label is None or mask.sum() < self.min_pixels:
                continue
            out.append(Detection(label=label, mask=mask, score=1.0, instance_id=int(inst)))
        return out


@dataclass
class GroundedSamConfig:
    detector_model: str = "IDEA-Research/grounding-dino-tiny"
    segmenter_model: str = "facebook/sam-vit-base"
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    device: str = "cuda"


class GroundedSamDetector:
    """Open-vocabulary detection (Grounding DINO) followed by box-prompted segmentation (SAM)."""

    def __init__(self, config: GroundedSamConfig | None = None) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor

        self.config = c = config or GroundedSamConfig()
        self.torch = torch
        self.det_processor = AutoProcessor.from_pretrained(c.detector_model)
        self.det_model = AutoModelForZeroShotObjectDetection.from_pretrained(c.detector_model)
        self.det_model.to(c.device).eval()
        self.sam_processor = SamProcessor.from_pretrained(c.segmenter_model)
        self.sam_model = SamModel.from_pretrained(c.segmenter_model)
        self.sam_model.to(c.device).eval()  # type: ignore[arg-type]

    def __call__(self, obs: NavObservation, vocabulary: list[str]) -> list[Detection]:
        torch, c = self.torch, self.config
        image = obs.rgb
        h, w = image.shape[:2]
        text = ". ".join(v.lower() for v in vocabulary) + "."
        with torch.inference_mode():
            inputs = self.det_processor(images=image, text=text, return_tensors="pt").to(c.device)
            outputs = self.det_model(**inputs)
            result = self.det_processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=c.box_threshold,
                text_threshold=c.text_threshold,
                target_sizes=[(h, w)],
            )[0]
            boxes = result["boxes"].cpu().numpy()
            if len(boxes) == 0:
                return []
            sam_inputs = self.sam_processor(
                images=image, input_boxes=[boxes.tolist()], return_tensors="pt"
            ).to(c.device)
            sam_out = self.sam_model(**sam_inputs, multimask_output=False)
            masks = self.sam_processor.image_processor.post_process_masks(
                sam_out.pred_masks.cpu(),
                sam_inputs["original_sizes"].cpu(),
                sam_inputs["reshaped_input_sizes"].cpu(),
            )[0][:, 0].numpy()
        labels = result["text_labels"]
        scores = result["scores"].cpu().numpy()
        return [
            Detection(label=str(lbl), mask=m.astype(bool), score=float(s))
            for lbl, m, s in zip(labels, masks, scores, strict=True)
            if lbl
        ]
