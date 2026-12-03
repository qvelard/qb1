"""Language-model access through any OpenAI-compatible endpoint (vLLM, Ollama, llama.cpp, hosted APIs)."""

from __future__ import annotations

import base64
import io
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class LanguageModel(Protocol):
    def __call__(self, prompt: str, image: np.ndarray | None = None) -> str: ...


@dataclass
class OpenAICompatibleConfig:
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5vl:7b"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 60.0


class OpenAICompatibleModel:
    """Text and vision-language queries. Images are sent as base64 PNG data URLs."""

    def __init__(self, config: OpenAICompatibleConfig | None = None) -> None:
        from openai import OpenAI

        self.config = config or OpenAICompatibleConfig()
        self.client = OpenAI(
            base_url=self.config.base_url,
            api_key=os.environ.get(self.config.api_key_env, "unused"),
            timeout=self.config.timeout_s,
        )

    def __call__(self, prompt: str, image: np.ndarray | None = None) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image is not None:
            content.append({"type": "image_url", "image_url": {"url": _png_data_url(image)}})
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": content}],  # type: ignore[list-item,misc]
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return response.choices[0].message.content or ""


class RuleBasedModel:
    """Deterministic stand-in for tests and LLM-free baselines.

    Answers probability questions from a co-occurrence table and returns empty answers otherwise.
    """

    def __init__(
        self, cooccurrence: dict[tuple[str, str], float] | None = None, default: float = 0.1
    ) -> None:
        self.cooccurrence = {tuple(sorted(k)): v for k, v in (cooccurrence or {}).items()}
        self.default = default

    def __call__(self, prompt: str, image: np.ndarray | None = None) -> str:
        pair = re.findall(r"\[A:\s*([^\]]+)\].*?\[B:\s*([^\]]+)\]", prompt)
        if pair:
            a, b = (s.strip().lower() for s in pair[0])
            if a == b:
                return "1.0"
            return str(self.cooccurrence.get(tuple(sorted((a, b))), self.default))
        return ""


def parse_probability(text: str, default: float = 0.0) -> float:
    match = re.search(r"\d*\.?\d+", text)
    if not match:
        return default
    return float(np.clip(float(match.group()), 0.0, 1.0))


def _png_data_url(image: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
