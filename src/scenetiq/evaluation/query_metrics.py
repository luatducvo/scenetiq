from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from scenetiq.evaluation.overlap import Overlap


@dataclass(frozen=True)
class QueryOutcome:
    returned: int
    correct: int
    targets: int
    found: int
    top1_hit: bool | None

    @property
    def precision(self) -> float:
        return self.correct / self.returned if self.returned else math.nan

    @property
    def recall(self) -> float:
        return self.found / self.targets if self.targets else math.nan

    @property
    def f1(self) -> float:
        if not self.targets:
            return math.nan
        if not self.returned or not self.correct:
            return 0.0
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    @property
    def rejected(self) -> bool:
        return self.returned == 0


def evaluate_answer(
    returned: Sequence[int], targets: Sequence[int], overlap: Overlap, iou_threshold: float
) -> QueryOutcome:
    columns = overlap.gt_columns(targets)
    iou = overlap.iou()
    hits_per_pred: list[set[int]] = []
    for pred_id in returned:
        row = overlap.pred_index(pred_id)
        if row is None or not len(columns):
            hits_per_pred.append(set())
            continue
        hits_per_pred.append({int(c) for c in columns[iou[row, columns] >= iou_threshold]})
    found = set().union(*hits_per_pred) if hits_per_pred else set()
    return QueryOutcome(
        returned=len(returned),
        correct=sum(1 for hits in hits_per_pred if hits),
        targets=len(targets),
        found=len(found),
        top1_hit=(bool(hits_per_pred[0]) if hits_per_pred else False) if targets else None,
    )


def mean(values: Sequence[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return float(np.mean(kept)) if kept else math.nan
