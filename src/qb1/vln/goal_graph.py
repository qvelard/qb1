"""Goal graphs and their alignment with the scene graph (UniGoal, Yin et al., CVPR 2025).

A goal of any kind (category, free-form description, image) is turned into a small graph of objects and
relations. The overlap between that graph and the scene graph selects the exploration stage:

1. low overlap: explore, biased toward the group most correlated with the goal;
2. partial overlap with at least two anchors: infer the goal position from the matched anchors;
3. full overlap: the goal is in the scene graph; navigate to it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from qb1.vln.llm import LanguageModel, parse_probability
from qb1.vln.scene_graph import SceneGraph


@dataclass
class GoalGraph:
    target: str
    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str, str]] = field(default_factory=list)  # (source, relation, target)

    def to_text(self) -> str:
        edges = ", ".join(f"{s} {r} {t}" for s, r, t in self.edges)
        return f"Nodes: {', '.join(self.nodes)}. Edges: {edges}."


GOAL_GRAPH_PROMPT = (
    "Extract the objects and their spatial relations from the navigation instruction below. Answer only with "
    'JSON of the form {{"target": "<object to reach>", "objects": ["..."], '
    '"relations": [{{"source": "...", "relation": "...", "target": "..."}}]}}. Use short lowercase nouns.\n'
    "Instruction: {instruction}"
)
COOCCURRENCE_PROMPT = (
    "What is the probability of A and B appearing together. [A:{a}], [B:{b}]. Even if you do not have enough "
    "information, you have to answer with a value from 0 to 1 anyway. Answer only the value of probability."
)
IMAGE_GOAL_PROMPT = (
    "Describe the object at the center of the image and the spatial relation of nearby objects to it, in one "
    "sentence."
)


def goal_from_category(category: str) -> GoalGraph:
    category = category.lower().strip()
    return GoalGraph(target=category, nodes=[category])


def goal_from_text(instruction: str, llm: LanguageModel) -> GoalGraph:
    """Parse an instruction into a goal graph; falls back to the last noun-like token on parse errors."""
    reply = llm(GOAL_GRAPH_PROMPT.format(instruction=instruction))
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    try:
        data = json.loads(match.group()) if match else {}
        target = str(data["target"]).lower()
        nodes = sorted({target, *(str(o).lower() for o in data.get("objects", []))})
        edges = [
            (str(r["source"]).lower(), str(r["relation"]).lower(), str(r["target"]).lower())
            for r in data.get("relations", [])
            if r.get("source") and r.get("target")
        ]
        return GoalGraph(target=target, nodes=nodes, edges=edges)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        words = re.findall(r"[a-z]+", instruction.lower())
        return goal_from_category(words[-1] if words else instruction)


def goal_from_image(image: np.ndarray, llm: LanguageModel) -> GoalGraph:
    return goal_from_text(llm(IMAGE_GOAL_PROMPT, image=image), llm)


@dataclass
class Alignment:
    overlap: float
    matched: dict[str, int]  # goal node label -> scene node id
    target_node: int | None


def align(goal: GoalGraph, scene: SceneGraph) -> Alignment:
    """Node/edge overlap between the goal graph and the scene graph.

    Node similarity is the fraction of goal nodes present in the scene; edge similarity the fraction of goal
    edges whose endpoints are both present (relation types are not compared, since scene relations are
    geometric). The overlap is their mean, following UniGoal's graph matcher.
    """
    matched: dict[str, int] = {}
    for label in goal.nodes:
        candidates = scene.find(label)
        if candidates:
            matched[label] = max(candidates, key=lambda n: (n.score, n.num_observations)).id
    node_sim = len(matched) / max(1, len(goal.nodes))
    edge_sim = (
        1.0
        if not goal.edges
        else sum(s in matched and t in matched for s, _, t in goal.edges) / len(goal.edges)
    )
    target = matched.get(goal.target)
    return Alignment(overlap=(node_sim + edge_sim) / 2, matched=matched, target_node=target)


def infer_target_position(goal: GoalGraph, scene: SceneGraph, alignment: Alignment) -> np.ndarray | None:
    """Stage 2: estimate the target position from matched anchors linked to it in the goal graph."""
    anchors = []
    for s, _, t in goal.edges:
        other = t if s == goal.target else s if t == goal.target else None
        if other is not None and other in alignment.matched:
            anchors.append(scene.nodes[alignment.matched[other]].center[:2])
    if not anchors:
        anchors = [scene.nodes[i].center[:2] for i in alignment.matched.values()]
    return np.mean(anchors, axis=0) if anchors else None


def most_correlated_group(
    goal: GoalGraph, scene: SceneGraph, llm: LanguageModel, cache: dict[tuple[str, str], float] | None = None
) -> np.ndarray | None:
    """Stage 1: centre of the object group whose contents most likely co-occur with the target."""
    cache = {} if cache is None else cache
    best, best_p = None, -1.0
    for group in scene.groups():
        p = 0.0
        for label in group.caption.split(", "):
            key = (goal.target, label)
            if key not in cache:
                cache[key] = parse_probability(llm(COOCCURRENCE_PROMPT.format(a=label, b=goal.target)))
            p = max(p, cache[key])
        if p > best_p:
            best, best_p = group.center[:2], p
    return best
