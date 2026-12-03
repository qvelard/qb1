"""Camera frames for hardware-in-the-loop runs.

A :class:`FrameSource` returns the latest RGB frame and, when the camera provides one, a metric depth image.
``OpenCVSource`` covers USB cameras and network streams (RTSP, MJPEG over HTTP, GStreamer pipelines) through
OpenCV. Depth depends on the camera fitted to the robot and is not implemented yet.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from qb1.envs.nav_env import CameraIntrinsics


@dataclass
class CameraConfig:
    source: str = "none"  # none | opencv
    url: str = "0"  # OpenCV device index or stream URL
    width: int = 640  # native frame size, before any downscaling
    height: int = 480
    fovy_deg: float = 58.0  # replace with calibrated intrinsics when available
    max_width: int | None = None  # downscale wider frames; None: use the link profile's value


class FrameSource(Protocol):
    intrinsics: CameraIntrinsics

    def read(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Latest (H, W, 3) uint8 RGB frame and optional (H, W) float32 depth in metres."""
        ...

    def close(self) -> None: ...


def _target_size(width: int, height: int, max_width: int | None) -> tuple[int, int]:
    if max_width is None or width <= max_width:
        return width, height
    return max_width, round(height * max_width / width)


def _scaled_intrinsics(cfg: CameraConfig, size: tuple[int, int]) -> CameraIntrinsics:
    return CameraIntrinsics.from_fovy(size[0], size[1], cfg.fovy_deg)


class StaticSource:
    """A constant mid-grey frame: lets the high-level loop run without a camera (tests, link checks)."""

    def __init__(self, cfg: CameraConfig, max_width: int | None = None) -> None:
        self.size = _target_size(cfg.width, cfg.height, cfg.max_width or max_width)
        self.intrinsics = _scaled_intrinsics(cfg, self.size)
        self.frame = np.full((self.size[1], self.size[0], 3), 128, dtype=np.uint8)

    def read(self) -> tuple[np.ndarray, np.ndarray | None]:
        return self.frame.copy(), None

    def close(self) -> None:
        pass


class OpenCVSource:
    """Reads frames continuously in a background thread so ``read`` always returns the newest one.

    Network streams buffer frames; reading on demand would return stale images, which a closed-loop
    planner must not see.
    """

    def __init__(self, cfg: CameraConfig, max_width: int | None = None) -> None:
        try:
            import cv2
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("OpenCV cameras need `pip install 'qb1[hil]'`") from e
        self._cv2 = cv2
        url: int | str = int(cfg.url) if cfg.url.isdigit() else cfg.url
        self._cap = cv2.VideoCapture(url)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {cfg.url!r}")
        self.size = _target_size(cfg.width, cfg.height, cfg.max_width or max_width)
        self.intrinsics = _scaled_intrinsics(cfg, self.size)
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="qb1-camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, bgr = self._cap.read()
            if not ok:
                continue
            if (bgr.shape[1], bgr.shape[0]) != self.size:
                bgr = self._cv2.resize(bgr, self.size, interpolation=self._cv2.INTER_AREA)
            with self._lock:
                self._frame = bgr[:, :, ::-1].copy()

    def read(self) -> tuple[np.ndarray, np.ndarray | None]:
        with self._lock:
            frame = self._frame
        if frame is None:
            raise RuntimeError("no camera frame received yet")
        return frame.copy(), None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


def make_source(cfg: CameraConfig, max_width: int | None = None) -> FrameSource:
    if cfg.source == "opencv":
        return OpenCVSource(cfg, max_width)
    if cfg.source == "none":
        return StaticSource(cfg, max_width)
    raise ValueError(f"unknown camera source {cfg.source!r}")
