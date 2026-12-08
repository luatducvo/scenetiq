from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.evaluation.average_precision import AP_THRESHOLDS, Detection, summarize
from scenetiq.evaluation.overlap import Overlap


@dataclass(frozen=True)
class ClassScore:
    ap: float
    ap50: float
    ap25: float
    ar: float
    rc50: float
    rc25: float


def closest_class(
    name_vectors: npt.ArrayLike, class_vectors: npt.ArrayLike
) -> npt.NDArray[np.int64]:
    names = np.asarray(name_vectors, dtype=np.float64).reshape(-1, np.shape(class_vectors)[-1])
    classes = np.asarray(class_vectors, dtype=np.float64)
    names = names / np.maximum(np.linalg.norm(names, axis=1, keepdims=True), 1e-12)
    classes = classes / np.maximum(np.linalg.norm(classes, axis=1, keepdims=True), 1e-12)
    return np.argmax(names @ classes.T, axis=1).astype(np.int64)


def class_detections(
    scene: str,
    instance_ids: Sequence[int],
    class_names: Sequence[str],
    confidences: Sequence[float],
) -> dict[str, list[Detection]]:
    out: dict[str, list[Detection]] = {}
    for instance_id, name, confidence in zip(instance_ids, class_names, confidences, strict=True):
        out.setdefault(name, []).append(Detection(scene, int(instance_id), float(confidence)))
    return out


def recall(
    detections: Sequence[Detection],
    targets: Mapping[str, Sequence[int]],
    overlaps: Mapping[str, Overlap],
    iou_threshold: float,
) -> float:
    total = 0
    found = 0
    for scene, ids in targets.items():
        overlap = overlaps[scene]
        columns = overlap.gt_columns(ids)
        total += len(columns)
        rows = [
            row
            for d in detections
            if d.scene == scene and (row := overlap.pred_index(d.pred_id)) is not None
        ]
        if len(columns) and rows:
            best = overlap.iou()[np.ix_(rows, columns)].max(axis=0)
            found += int((best >= iou_threshold).sum())
    return found / total if total else math.nan


def score_class(
    detections: Sequence[Detection],
    targets: Mapping[str, Sequence[int]],
    overlaps: Mapping[str, Overlap],
) -> ClassScore:
    summary = summarize(detections, targets, overlaps)
    recalls = [recall(detections, targets, overlaps, t) for t in AP_THRESHOLDS]
    return ClassScore(
        ap=summary.ap,
        ap50=summary.ap50,
        ap25=summary.ap25,
        ar=float(np.mean(recalls)) if not any(math.isnan(r) for r in recalls) else math.nan,
        rc50=recalls[0],
        rc25=recall(detections, targets, overlaps, 0.25),
    )


def mean_scores(scores: Sequence[ClassScore]) -> ClassScore:
    def average(values: list[float]) -> float:
        valid = [v for v in values if not math.isnan(v)]
        return float(np.mean(valid)) if valid else math.nan

    return ClassScore(
        ap=average([s.ap for s in scores]),
        ap50=average([s.ap50 for s in scores]),
        ap25=average([s.ap25 for s in scores]),
        ar=average([s.ar for s in scores]),
        rc50=average([s.rc50 for s in scores]),
        rc25=average([s.rc25 for s in scores]),
    )
