"""Fast-marching geodesic planning on the occupancy grid.

Geodesic distances come from ``scikit-fmm`` with obstacles masked out, as in the FMM planner used by SemExp
and UniGoal.
"""

from __future__ import annotations

import numpy as np
import skfmm


def geodesic_distance(traversible: np.ndarray, goal_cells: np.ndarray) -> np.ndarray:
    """Distance in cells from every traversible cell to the nearest goal cell; ``inf`` where unreachable."""
    phi = np.ones(traversible.shape)
    goal_cells = np.atleast_2d(goal_cells)
    phi[goal_cells[:, 0], goal_cells[:, 1]] = -1.0
    mask = ~traversible
    mask[goal_cells[:, 0], goal_cells[:, 1]] = False
    masked: np.ma.MaskedArray = np.ma.MaskedArray(phi, mask=mask)
    try:
        dist = skfmm.distance(masked, dx=1.0)
    except ValueError:  # goal not connected to any traversible cell
        return np.full(traversible.shape, np.inf)
    out = np.asarray(dist.filled(np.inf), dtype=float)
    out[goal_cells[:, 0], goal_cells[:, 1]] = 0.0
    return out


def next_waypoint(distance: np.ndarray, start: np.ndarray, step_cells: int) -> np.ndarray | None:
    """Cell within ``step_cells`` of ``start`` that is closest to the goal along the geodesic field."""
    r0, c0 = start
    h, w = distance.shape
    r_lo, r_hi = max(0, r0 - step_cells), min(h, r0 + step_cells + 1)
    c_lo, c_hi = max(0, c0 - step_cells), min(w, c0 + step_cells + 1)
    window = distance[r_lo:r_hi, c_lo:c_hi]
    rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
    inside = (rr - r0) ** 2 + (cc - c0) ** 2 <= step_cells**2
    window = np.where(inside, window, np.inf)
    if not np.isfinite(window).any():
        return None
    i, j = np.unravel_index(np.argmin(window), window.shape)
    return np.array([r_lo + i, c_lo + j])


def score_frontiers(
    frontier_cells: np.ndarray,
    dist_from_robot_m: np.ndarray,
    dist_from_guide_m: np.ndarray | None = None,
    min_distance_m: float = 1.2,
    horizon_m: float = 10.0,
) -> np.ndarray:
    """Score frontiers: prefer near ones beyond ``min_distance_m``; optionally near a guidance point.

    Same functional form as UniGoal's frontier selection. Frontiers closer than ``min_distance_m`` or
    unreachable get ``-inf``.
    """
    d = np.asarray(dist_from_robot_m, dtype=float)
    scores = horizon_m - (np.clip(d, 0, horizon_m + min_distance_m) - min_distance_m)
    if dist_from_guide_m is not None:
        g = np.asarray(dist_from_guide_m, dtype=float)
        scores = scores + 1.0 - (np.clip(g, 0, horizon_m + min_distance_m) - min_distance_m) / horizon_m
    scores[(d < min_distance_m) | ~np.isfinite(d)] = -np.inf
    return scores
