from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Overlap:
    pred_ids: IntArray
    gt_ids: IntArray
    intersection: IntArray
    pred_sizes: IntArray
    gt_sizes: IntArray
    pred_ignored: IntArray

    def iou(self) -> npt.NDArray[np.float64]:
        union = self.pred_sizes[:, None] + self.gt_sizes[None, :] - self.intersection
        return np.where(union > 0, self.intersection / np.maximum(union, 1), 0.0)

    def pred_index(self, pred_id: int) -> int | None:
        found = np.flatnonzero(self.pred_ids == pred_id)
        return int(found[0]) if len(found) else None

    def gt_columns(self, gt_ids: Sequence[int]) -> IntArray:
        return np.flatnonzero(np.isin(self.gt_ids, np.asarray(gt_ids, dtype=np.int64)))


def transfer_labels(
    source_points: npt.ArrayLike,
    source_labels: npt.ArrayLike,
    target_points: npt.ArrayLike,
    max_distance: float,
) -> npt.NDArray[np.int32]:
    from scipy.spatial import KDTree

    labels = np.asarray(source_labels, dtype=np.int32)
    target = np.asarray(target_points, dtype=np.float64)
    out = np.full(len(target), -1, dtype=np.int32)
    if len(labels) == 0:
        return out
    tree = KDTree(np.asarray(source_points, dtype=np.float64))
    distance, index = tree.query(target, distance_upper_bound=max_distance, workers=-1)
    hit = np.isfinite(distance)
    out[hit] = labels[index[hit]]
    return out


def overlap_from_labels(
    pred_labels: npt.ArrayLike, gt_labels: npt.ArrayLike, ignore: npt.ArrayLike
) -> Overlap:
    pred = np.asarray(pred_labels, dtype=np.int64)
    gt = np.asarray(gt_labels, dtype=np.int64)
    ignored = np.asarray(ignore, dtype=bool)
    if not (pred.shape == gt.shape == ignored.shape):
        raise ValueError(f"label shapes differ: {pred.shape}, {gt.shape}, {ignored.shape}")
    pred_ids = np.unique(pred[pred >= 0])
    gt_ids = np.unique(gt[gt >= 0])
    has_pred = pred >= 0
    pred_index = np.searchsorted(pred_ids, pred[has_pred])
    gt_index = np.searchsorted(gt_ids, gt[gt >= 0])
    both = has_pred & (gt >= 0)
    joint = np.searchsorted(pred_ids, pred[both]) * len(gt_ids) + np.searchsorted(gt_ids, gt[both])
    intersection = np.bincount(joint, minlength=len(pred_ids) * len(gt_ids))
    return Overlap(
        pred_ids=pred_ids,
        gt_ids=gt_ids,
        intersection=intersection.reshape(len(pred_ids), len(gt_ids)).astype(np.int64),
        pred_sizes=np.bincount(pred_index, minlength=len(pred_ids)).astype(np.int64),
        gt_sizes=np.bincount(gt_index, minlength=len(gt_ids)).astype(np.int64),
        pred_ignored=np.bincount(
            np.searchsorted(pred_ids, pred[has_pred & ignored]), minlength=len(pred_ids)
        ).astype(np.int64),
    )


def overlap_from_masks(
    masks: Sequence[npt.ArrayLike], gt_labels: npt.ArrayLike, ignore: npt.ArrayLike
) -> Overlap:
    gt = np.asarray(gt_labels, dtype=np.int64)
    ignored = np.asarray(ignore, dtype=bool)
    gt_ids = np.unique(gt[gt >= 0])
    intersection = np.zeros((len(masks), len(gt_ids)), dtype=np.int64)
    pred_sizes = np.zeros(len(masks), dtype=np.int64)
    pred_ignored = np.zeros(len(masks), dtype=np.int64)
    for row, mask in enumerate(masks):
        index = np.asarray(mask, dtype=np.int64)
        labels = gt[index]
        labelled = labels >= 0
        intersection[row] = np.bincount(
            np.searchsorted(gt_ids, labels[labelled]), minlength=len(gt_ids)
        )
        pred_sizes[row] = len(index)
        pred_ignored[row] = int(ignored[index].sum())
    return Overlap(
        pred_ids=np.arange(len(masks), dtype=np.int64),
        gt_ids=gt_ids,
        intersection=intersection,
        pred_sizes=pred_sizes,
        gt_sizes=np.bincount(np.searchsorted(gt_ids, gt[gt >= 0]), minlength=len(gt_ids)).astype(
            np.int64
        ),
        pred_ignored=pred_ignored,
    )
