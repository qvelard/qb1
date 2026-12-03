"""Procedural indoor scenes for MuJoCo: a walled area with labelled box-shaped objects.

These scenes exercise the navigation pipeline end to end (mapping, exploration, goal reaching with an oracle
detector from the segmentation buffer). They are not photorealistic; evaluating open-vocabulary detectors
requires textured scenes, e.g. loaded through Isaac Sim.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from qb1.description import RobotDescription, build_mjcf

PALETTE = {
    "chair": (0.80, 0.25, 0.20),
    "table": (0.55, 0.35, 0.20),
    "sofa": (0.20, 0.35, 0.75),
    "bed": (0.85, 0.85, 0.55),
    "tv": (0.10, 0.10, 0.10),
    "plant": (0.20, 0.65, 0.25),
    "refrigerator": (0.90, 0.90, 0.92),
}
SIZES = {  # half extents (m)
    "chair": (0.25, 0.25, 0.45),
    "table": (0.60, 0.40, 0.38),
    "sofa": (0.90, 0.40, 0.40),
    "bed": (1.00, 0.80, 0.30),
    "tv": (0.50, 0.08, 0.35),
    "plant": (0.20, 0.20, 0.50),
    "refrigerator": (0.40, 0.35, 0.90),
}


@dataclass(frozen=True)
class SceneObject:
    name: str
    category: str
    position: tuple[float, float]


@dataclass(frozen=True)
class SceneSpec:
    size: tuple[float, float] = (10.0, 8.0)
    num_objects: int = 8
    seed: int = 0
    wall_height: float = 1.2
    min_start_clearance_m: float = 2.0


def build_scene(
    desc: RobotDescription, spec: SceneSpec, timestep: float = 0.005
) -> tuple[str, list[SceneObject]]:
    """Return (MJCF XML, object list). The robot starts at the origin facing +x."""
    root = ET.fromstring(build_mjcf(desc, timestep=timestep))
    world = root.find("worldbody")
    assert world is not None
    rng = np.random.default_rng(spec.seed)
    sx, sy = spec.size[0] / 2, spec.size[1] / 2
    h = spec.wall_height / 2
    for name, pos, half in (
        ("wall_north", (0, sy, h), (sx, 0.05, h)),
        ("wall_south", (0, -sy, h), (sx, 0.05, h)),
        ("wall_east", (sx, 0, h), (0.05, sy, h)),
        ("wall_west", (-sx, 0, h), (0.05, sy, h)),
    ):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, half)),
            rgba="0.85 0.82 0.78 1",
            contype="1",
            conaffinity="1",
        )

    objects: list[SceneObject] = []
    categories = list(PALETTE)
    for i in range(spec.num_objects):
        cat = categories[i % len(categories)]
        half = SIZES[cat]
        for _ in range(100):
            x = rng.uniform(-sx + half[0] + 0.2, sx - half[0] - 0.2)
            y = rng.uniform(-sy + half[1] + 0.2, sy - half[1] - 0.2)
            gap_to_start = np.hypot(max(abs(x) - half[0], 0.0), max(abs(y) - half[1], 0.0))
            far_from_start = gap_to_start > spec.min_start_clearance_m
            far_from_others = all(np.hypot(x - o.position[0], y - o.position[1]) > 1.2 for o in objects)
            if far_from_start and far_from_others:
                break
        name = f"{cat}_{i}"
        rgba = (*PALETTE[cat], 1.0)
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=f"{x} {y} {half[2]}",
            size=" ".join(map(str, half)),
            rgba=" ".join(map(str, rgba)),
            contype="1",
            conaffinity="1",
        )
        objects.append(SceneObject(name, cat, (float(x), float(y))))

    ET.indent(root)
    return ET.tostring(root, encoding="unicode"), objects
