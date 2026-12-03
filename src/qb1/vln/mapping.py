"""Top-down occupancy mapping from metric depth.

Map conventions: square grid of ``size_m`` metres at ``resolution_m`` per cell, centred on the world origin
(the start pose). Cell (row, col) covers world x = (col - c) * res, y = (row - c) * res with c = size // 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from qb1.envs.nav_env import NavObservation, depth_to_points


@dataclass
class MapConfig:
    size_m: float = 24.0
    resolution_m: float = 0.05
    floor_height_m: float = 0.0  # world z of the floor
    obstacle_min_height_m: float = 0.08
    obstacle_max_height_m: float = 1.0
    depth_stride: int = 2
    max_range_m: float = 5.0


class OccupancyMap:
    """Obstacle, explored and per-cell visit layers."""

    def __init__(self, config: MapConfig | None = None) -> None:
        self.config = config or MapConfig()
        n = round(self.config.size_m / self.config.resolution_m)
        self.shape = (n, n)
        self.obstacle = np.zeros(self.shape, dtype=bool)
        self.explored = np.zeros(self.shape, dtype=bool)
        self.visited = np.zeros(self.shape, dtype=bool)

    @property
    def center(self) -> int:
        return self.shape[0] // 2

    def world_to_cell(self, xy: np.ndarray) -> np.ndarray:
        """World (..., 2) -> integer cells (..., 2) as (row, col)."""
        xy = np.asarray(xy, dtype=float)
        col = np.floor(xy[..., 0] / self.config.resolution_m).astype(int) + self.center
        row = np.floor(xy[..., 1] / self.config.resolution_m).astype(int) + self.center
        return np.stack([row, col], axis=-1)

    def cell_to_world(self, cell: np.ndarray) -> np.ndarray:
        cell = np.asarray(cell, dtype=float)
        res = self.config.resolution_m
        x = (cell[..., 1] - self.center + 0.5) * res
        y = (cell[..., 0] - self.center + 0.5) * res
        return np.stack([x, y], axis=-1)

    def in_bounds(self, cells: np.ndarray) -> np.ndarray:
        return (
            (cells[..., 0] >= 0)
            & (cells[..., 0] < self.shape[0])
            & (cells[..., 1] >= 0)
            & (cells[..., 1] < self.shape[1])
        )

    def world_points(self, obs: NavObservation) -> np.ndarray:
        depth = obs.depth.copy()
        depth[depth > self.config.max_range_m] = 0.0
        pts = depth_to_points(depth, obs.intrinsics, stride=self.config.depth_stride)
        return pts @ obs.camera_pose[:3, :3].T + obs.camera_pose[:3, 3]

    def update(self, obs: NavObservation) -> None:
        c = self.config
        pts = self.world_points(obs)
        height = pts[:, 2] - c.floor_height_m
        cells = self.world_to_cell(pts[:, :2])
        ok = self.in_bounds(cells)
        cells, height = cells[ok], height[ok]

        is_obstacle = (height > c.obstacle_min_height_m) & (height < c.obstacle_max_height_m)
        obs_cells = cells[is_obstacle]
        self.obstacle[obs_cells[:, 0], obs_cells[:, 1]] = True

        # Free space: cells along rays from the camera to every observed point.
        origin = self.world_to_cell(obs.camera_pose[:2, 3])
        targets = cells[:: max(1, len(cells) // 4000)] if len(cells) else cells
        for t in _ray_cells(origin, targets):
            self.explored[t[:, 0], t[:, 1]] = True
        self.explored[cells[:, 0], cells[:, 1]] = True

        base = self.world_to_cell(obs.position[:2])
        if self.in_bounds(base):
            self.visited[base[0], base[1]] = True

    def mark_obstacle_ahead(
        self, position: np.ndarray, yaw: float, distance_m: float = 0.3, width_m: float = 0.3
    ) -> None:
        """Record an obstacle in front of the robot after a collision."""
        ahead = np.asarray(position[:2]) + distance_m * np.array([np.cos(yaw), np.sin(yaw)])
        lateral = np.array([-np.sin(yaw), np.cos(yaw)])
        for s in np.linspace(-width_m / 2, width_m / 2, 7):
            cell = self.world_to_cell(ahead + s * lateral)
            if self.in_bounds(cell):
                self.obstacle[cell[0], cell[1]] = True

    def traversible(self, robot_radius_m: float = 0.25) -> np.ndarray:
        """Cells not within ``robot_radius_m`` of an obstacle. Unknown space counts as traversible."""
        r = max(1, int(np.ceil(robot_radius_m / self.config.resolution_m)))
        disk = _disk(r)
        inflated = ndimage.binary_dilation(self.obstacle, structure=disk)
        return ~inflated | self.visited

    def frontiers(self, min_size: int = 10) -> np.ndarray:
        """Cells on the boundary between explored free space and unknown space, as (N, 2) array."""
        free = self.explored & ~ndimage.binary_dilation(self.obstacle, structure=_disk(2))
        unknown = ~self.explored
        boundary = free & ndimage.binary_dilation(unknown, structure=_disk(1))
        labels, n = ndimage.label(boundary, structure=np.ones((3, 3)))
        if n == 0:
            return np.zeros((0, 2), dtype=int)
        sizes = ndimage.sum(boundary, labels, index=np.arange(1, n + 1))
        keep = np.isin(labels, np.flatnonzero(sizes >= min_size) + 1)
        return np.argwhere(keep)


def _disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius


def _ray_cells(origin: np.ndarray, targets: np.ndarray) -> list[np.ndarray]:
    if len(targets) == 0:
        return []
    length = int(np.max(np.abs(targets - origin))) + 1
    t = np.linspace(0.0, 1.0, length)[:, None, None]
    pts = np.rint(origin[None, None, :] + t * (targets[None, :, :] - origin[None, None, :])).astype(int)
    return [pts.reshape(-1, 2)]
