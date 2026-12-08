from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from scenetiq.evaluation.overlap import Overlap

AP_THRESHOLDS = tuple(float(t) for t in np.arange(0.5, 0.95 + 1e-9, 0.05))


@dataclass(frozen=True)
class Detection:
    scene: str
    pred_id: int
    confidence: float


@dataclass(frozen=True)
class ApSummary:
    ap: float
    ap50: float
    ap25: float


def _curve_area(y_true: list[bool], y_score: list[float], missed: int) -> float:
    total = sum(y_true) + missed
    if total == 0:
        return math.nan
    if not y_true:
        return 0.0
    order = np.argsort(np.asarray(y_score, dtype=np.float64), kind="stable")
    score_sorted = np.asarray(y_score, dtype=np.float64)[order]
    true_sorted = np.asarray(y_true, dtype=np.float64)[order]
    cumsum = np.append(np.cumsum(true_sorted), 0.0)
    _, unique_index = np.unique(score_sorted, return_index=True)
    examples = len(score_sorted)
    found = cumsum[-2]
    precision = np.zeros(len(unique_index) + 1)
    recall = np.zeros(len(unique_index) + 1)
    for row, start in enumerate(unique_index):
        below = cumsum[start - 1]
        tp = found - below
        fp = examples - start - tp
        precision[row] = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall[row] = tp / total
    precision[-1], recall[-1] = 1.0, 0.0
    padded = np.concatenate([[recall[0]], recall, [0.0]])
    widths = np.convolve(padded, [-0.5, 0.0, 0.5], "valid")
    return float(np.dot(precision, widths))


def average_precision(
    detections: Sequence[Detection],
    targets: Mapping[str, Sequence[int]],
    overlaps: Mapping[str, Overlap],
    iou_threshold: float,
) -> float:
    columns = {scene: overlaps[scene].gt_columns(ids) for scene, ids in targets.items()}
    ious = {scene: overlaps[scene].iou() for scene in targets}
    total = sum(len(c) for c in columns.values())
    if total == 0:
        return math.nan
    matched: dict[str, set[int]] = {scene: set() for scene in targets}
    y_true: list[bool] = []
    y_score: list[float] = []
    for det in sorted(detections, key=lambda d: -d.confidence):
        if det.scene not in targets:
            continue
        overlap = overlaps[det.scene]
        row = overlap.pred_index(det.pred_id)
        if row is None or overlap.pred_sizes[row] == 0:
            continue
        cols = columns[det.scene]
        row_iou = ious[det.scene][row, cols] if len(cols) else np.zeros(0)
        free = [
            (float(row_iou[k]), int(c))
            for k, c in enumerate(cols)
            if c not in matched[det.scene] and row_iou[k] >= iou_threshold
        ]
        if free:
            matched[det.scene].add(max(free)[1])
            y_true.append(True)
            y_score.append(det.confidence)
            continue
        if any(row_iou[k] >= iou_threshold for k in range(len(cols))):
            y_true.append(False)
            y_score.append(det.confidence)
            continue
        if overlap.pred_ignored[row] / overlap.pred_sizes[row] > iou_threshold:
            continue
        y_true.append(False)
        y_score.append(det.confidence)
    missed = total - sum(len(m) for m in matched.values())
    return _curve_area(y_true, y_score, missed)


def summarize(
    detections: Sequence[Detection],
    targets: Mapping[str, Sequence[int]],
    overlaps: Mapping[str, Overlap],
) -> ApSummary:
    aps = [average_precision(detections, targets, overlaps, t) for t in AP_THRESHOLDS]
    return ApSummary(
        ap=float(np.mean(aps)) if not any(math.isnan(a) for a in aps) else math.nan,
        ap50=aps[0],
        ap25=average_precision(detections, targets, overlaps, 0.25),
    )
