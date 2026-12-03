"""Incremental 3D scene graph built from 2D detections and depth.

Object nodes are fused across frames by label and 3D proximity; edges encode geometric relations computed
from object positions; groups are spatial clusters of objects (a proxy for rooms or functional areas).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qb1.envs.nav_env import NavObservation, depth_to_points
from qb1.vln.perception import Detection


@dataclass
class ObjectNode:
    id: int
    label: str
    points: np.ndarray  # (N, 3) world points, voxel-downsampled
    score: float
    num_observations: int = 1
    instance_id: int | None = None

    @property
    def center(self) -> np.ndarray:
        return self.points.mean(axis=0)


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    relation: str


@dataclass
class Group:
    members: list[int]
    center: np.ndarray
    caption: str = ""


@dataclass
class SceneGraphConfig:
    voxel_m: float = 0.05
    merge_distance_m: float = 0.5
    near_distance_m: float = 1.5
    group_distance_m: float = 2.5
    min_points: int = 30
    max_depth_m: float = 5.0


@dataclass
class SceneGraph:
    config: SceneGraphConfig = field(default_factory=SceneGraphConfig)
    nodes: dict[int, ObjectNode] = field(default_factory=dict)
    _next_id: int = 0

    def update(self, obs: NavObservation, detections: list[Detection]) -> list[int]:
        """Fuse detections into the graph. Returns the ids of nodes touched by this frame."""
        touched = []
        for det in detections:
            pts = self._backproject(obs, det.mask)
            if len(pts) < self.config.min_points:
                continue
            node = self._match(det, pts)
            if node is None:
                node = ObjectNode(self._next_id, det.label, pts, det.score, instance_id=det.instance_id)
                self.nodes[node.id] = node
                self._next_id += 1
            else:
                node.points = _voxel_downsample(np.vstack([node.points, pts]), self.config.voxel_m)
                node.score = max(node.score, det.score)
                node.num_observations += 1
            touched.append(node.id)
        return touched

    def find(self, label: str) -> list[ObjectNode]:
        label = label.lower()
        return [n for n in self.nodes.values() if n.label.lower() == label]

    def edges(self) -> list[Edge]:
        """Geometric relations: ``near`` (planar distance) and ``on`` (vertical stacking)."""
        out = []
        nodes = list(self.nodes.values())
        for i, a in enumerate(nodes):
            for b in nodes[i + 1 :]:
                ca, cb = a.center, b.center
                planar = float(np.linalg.norm(ca[:2] - cb[:2]))
                if planar < 0.3 and abs(ca[2] - cb[2]) > 0.2:
                    top, bottom = (a, b) if ca[2] > cb[2] else (b, a)
                    out.append(Edge(top.id, bottom.id, "on"))
                elif planar < self.config.near_distance_m:
                    out.append(Edge(a.id, b.id, "near"))
        return out

    def groups(self) -> list[Group]:
        """Single-linkage clusters of object centres within ``group_distance_m``."""
        ids = list(self.nodes)
        if not ids:
            return []
        centers = np.array([self.nodes[i].center[:2] for i in ids])
        parent = list(range(len(ids)))

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        d = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        for i, j in zip(*np.nonzero(np.triu(d < self.config.group_distance_m, k=1)), strict=True):
            parent[root(i)] = root(j)
        clusters: dict[int, list[int]] = {}
        for k, node_id in enumerate(ids):
            clusters.setdefault(root(k), []).append(node_id)
        groups = []
        for members in clusters.values():
            labels = sorted({self.nodes[m].label for m in members})
            center = np.mean([self.nodes[m].center for m in members], axis=0)
            groups.append(Group(members, center, caption=", ".join(labels)))
        return groups

    def to_text(self) -> str:
        nodes = ", ".join(f"{n.label}#{n.id}" for n in self.nodes.values())
        edges = ", ".join(f"{e.source} {e.relation} {e.target}" for e in self.edges())
        return f"Nodes: {nodes}. Edges: {edges}."

    # -- internals

    def _backproject(self, obs: NavObservation, mask: np.ndarray) -> np.ndarray:
        depth = np.where(mask, obs.depth, 0.0)
        depth[depth > self.config.max_depth_m] = 0.0
        pts = depth_to_points(depth, obs.intrinsics)
        if len(pts) == 0:
            return pts
        pts = pts @ obs.camera_pose[:3, :3].T + obs.camera_pose[:3, 3]
        pts = _voxel_downsample(pts, self.config.voxel_m)
        # Drop depth-edge outliers far from the mask's median point.
        dist = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        return pts[dist < np.percentile(dist, 95) + 0.1]

    def _match(self, det: Detection, pts: np.ndarray) -> ObjectNode | None:
        center = pts.mean(axis=0)
        best, best_d = None, self.config.merge_distance_m
        for node in self.nodes.values():
            if node.label != det.label:
                continue
            if det.instance_id is not None and node.instance_id == det.instance_id:
                return node
            d = float(np.min(np.linalg.norm(node.points[:, None, :2] - center[None, None, :2], axis=-1)))
            if d < best_d:
                best, best_d = node, d
        return best


def _voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) == 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]
