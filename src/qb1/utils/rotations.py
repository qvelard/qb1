"""Quaternion helpers in numpy only (no simulator import), shared by simulation and onboard code.

Quaternions are scalar-first ``(w, x, y, z)`` and rotate body-frame vectors into the world frame.
"""

from __future__ import annotations

import numpy as np


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame vectors ``v`` (..., 3) into the body frame given quaternions (..., 4)."""
    w = q_wxyz[..., :1]
    xyz = q_wxyz[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def yaw_from_quat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (q_wxyz[..., i] for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
    """Unit gravity direction in the body frame: (0, 0, -1) when the base is level."""
    return quat_rotate_inverse(np.asarray(q_wxyz, dtype=np.float64), np.array([0.0, 0.0, -1.0]))


def tilt(q_wxyz: np.ndarray) -> float:
    """Angle (rad) between the base z axis and the world vertical."""
    return float(np.arccos(np.clip(-projected_gravity(q_wxyz)[..., 2], -1.0, 1.0)))
