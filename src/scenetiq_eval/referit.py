from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Box = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]

SCANREFER_CLASSES: dict[int, str] = {
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    8: "door",
    9: "window",
    10: "bookshelf",
    11: "picture",
    12: "counter",
    14: "desk",
    16: "curtain",
    24: "refrigerator",
    28: "shower curtain",
    33: "toilet",
    34: "sink",
    36: "bathtub",
}
OTHERS = "others"
VIEW_DEPENDENT_WORDS = frozenset(
    {
        "front",
        "behind",
        "back",
        "right",
        "left",
        "facing",
        "leftmost",
        "rightmost",
        "looking",
        "across",
    }
)
EASY_MAX_OBJECTS = 2
SCANREFER_IOUS = (0.25, 0.5)
SCANREFER_SPLITS: dict[str, str | None] = {
    "Overall": None,
    "Unique": "unique",
    "Multiple": "multiple",
}
NR3D_SPLITS: dict[str, str | None] = {
    "Overall": None,
    "Easy": "easy",
    "Hard": "hard",
    "View-dep": "view_dep",
    "View-indep": "view_indep",
}


@dataclass(frozen=True)
class Stimulus:
    scene: str
    label: str
    n_objects: int
    target_id: int
    distractor_ids: tuple[int, ...]


@dataclass(frozen=True)
class Accuracy:
    count: int
    value: float


def scanrefer_class(nyu40_id: int) -> str:
    return SCANREFER_CLASSES.get(nyu40_id, OTHERS)


def multiplicity(classes: Mapping[int, str], target: int) -> str:
    if target not in classes:
        raise KeyError(f"object {target} is not in the scene")
    same = sum(1 for name in classes.values() if name == classes[target])
    return "unique" if same == 1 else "multiple"


def parse_stimulus(text: str) -> Stimulus:
    parts = text.split("-", 4)
    if len(parts) < 4:
        raise ValueError(f"not a stimulus id: {text!r}")
    try:
        n_objects, target = int(parts[2]), int(parts[3])
        distractors = tuple(int(p) for p in parts[4].split("-")) if len(parts) == 5 else ()
    except ValueError as exc:
        raise ValueError(f"not a stimulus id: {text!r}") from exc
    return Stimulus(parts[0], parts[1], n_objects, target, distractors)


def parse_tokens(raw: str) -> list[str]:
    text = raw.strip()
    if text.startswith("["):
        value = ast.literal_eval(text)
        return [str(t).lower() for t in value]
    return text.lower().split()


def nr3d_tags(n_objects: int, tokens: Sequence[str]) -> tuple[str, str]:
    difficulty = "easy" if n_objects <= EASY_MAX_OBJECTS else "hard"
    dependent = any(t in VIEW_DEPENDENT_WORDS for t in tokens)
    return difficulty, "view_dep" if dependent else "view_indep"


def box_from_points(points: npt.ArrayLike) -> Box | None:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array):
        return None
    return array.min(axis=0), array.max(axis=0)


def box_iou(a: Box, b: Box) -> float:
    overlap = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    if np.any(overlap <= 0):
        return 0.0
    intersection = float(np.prod(overlap))
    union = float(np.prod(a[1] - a[0]) + np.prod(b[1] - b[0])) - intersection
    return intersection / union if union > 0 else 0.0


def box_hits(ious: Sequence[float | None], threshold: float) -> list[bool]:
    return [iou is not None and iou >= threshold for iou in ious]


def accuracy_by_split(
    hits: Sequence[bool], tags: Sequence[Sequence[str]], splits: Mapping[str, str | None]
) -> dict[str, Accuracy]:
    if len(hits) != len(tags):
        raise ValueError(f"{len(hits)} outcomes but {len(tags)} tag lists")
    scores: dict[str, Accuracy] = {}
    for name, tag in splits.items():
        chosen = [h for h, t in zip(hits, tags, strict=True) if tag is None or tag in t]
        value = sum(chosen) / len(chosen) if chosen else math.nan
        scores[name] = Accuracy(len(chosen), value)
    return scores
