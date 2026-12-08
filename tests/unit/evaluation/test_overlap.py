import numpy as np
import pytest

from scenetiq.evaluation.overlap import overlap_from_labels, overlap_from_masks, transfer_labels


def test_overlap_from_labels_counts_points() -> None:
    pred = np.array([0, 0, 0, 1, 1, -1, 1])
    gt = np.array([5, 5, -1, 7, 7, 7, -1])
    ignore = np.array([False, False, True, False, False, False, True])
    overlap = overlap_from_labels(pred, gt, ignore)
    assert overlap.pred_ids.tolist() == [0, 1]
    assert overlap.gt_ids.tolist() == [5, 7]
    assert overlap.intersection.tolist() == [[2, 0], [0, 2]]
    assert overlap.pred_sizes.tolist() == [3, 3]
    assert overlap.gt_sizes.tolist() == [2, 3]
    assert overlap.pred_ignored.tolist() == [1, 1]
    np.testing.assert_allclose(overlap.iou(), [[2 / 3, 0.0], [0.0, 0.5]])


def test_overlap_from_labels_refuses_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        overlap_from_labels(np.zeros(3), np.zeros(4), np.zeros(3, dtype=bool))


def test_overlap_from_masks_matches_labels_for_disjoint_masks() -> None:
    gt = np.array([5, 5, -1, 7, 7, 7, -1])
    ignore = np.array([False, False, True, False, False, False, True])
    by_masks = overlap_from_masks([np.array([0, 1, 2]), np.array([3, 4, 6])], gt, ignore)
    by_labels = overlap_from_labels(np.array([0, 0, 0, 1, 1, -1, 1]), gt, ignore)
    np.testing.assert_array_equal(by_masks.intersection, by_labels.intersection)
    np.testing.assert_array_equal(by_masks.pred_ignored, by_labels.pred_ignored)
    np.testing.assert_allclose(by_masks.iou(), by_labels.iou())


def test_overlap_lookups() -> None:
    overlap = overlap_from_labels(np.array([3, 3]), np.array([8, 9]), np.zeros(2, dtype=bool))
    assert overlap.pred_index(3) == 0
    assert overlap.pred_index(4) is None
    assert overlap.gt_columns([9, 10]).tolist() == [1]


def test_transfer_labels_takes_the_nearest_point_within_reach() -> None:
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    target = np.array([[0.01, 0.0, 0.0], [0.98, 0.0, 0.0], [5.0, 0.0, 0.0]])
    assert transfer_labels(source, [4, 9], target, 0.05).tolist() == [4, 9, -1]
    assert transfer_labels(np.zeros((0, 3)), [], target, 0.05).tolist() == [-1, -1, -1]
