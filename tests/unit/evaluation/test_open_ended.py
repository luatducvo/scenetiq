import math

import numpy as np
import pytest

from scenetiq.evaluation.average_precision import Detection
from scenetiq.evaluation.open_ended import (
    class_detections,
    closest_class,
    mean_scores,
    recall,
    score_class,
)
from scenetiq.evaluation.overlap import overlap_from_labels

PRED = np.array([0, 0, 1, 2, 2, 2])
GT = np.array([10, 10, 11, 11, 11, 11])
OVERLAPS = {"s": overlap_from_labels(PRED, GT, np.zeros(6, bool))}


def test_closest_class_picks_highest_cosine() -> None:
    names = np.array([[2.0, 0.1], [0.0, 3.0], [-1.0, -1.0]])
    classes = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.1]])
    assert closest_class(names, classes).tolist() == [0, 1, 2]


def test_closest_class_ignores_vector_length() -> None:
    assert closest_class(np.array([[100.0, 1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])).tolist() == [
        1
    ]


def test_class_detections_groups_by_name() -> None:
    out = class_detections("s", [4, 5, 6], ["chair", "table", "chair"], [0.9, 0.8, 0.7])
    assert [d.pred_id for d in out["chair"]] == [4, 6]
    assert out["table"] == [Detection("s", 5, 0.8)]


def test_recall_counts_objects_matched_by_any_prediction() -> None:
    dets = [Detection("s", 0, 0.9), Detection("s", 1, 0.8)]
    assert recall(dets, {"s": [10, 11]}, OVERLAPS, 0.5) == pytest.approx(0.5)
    assert recall(dets, {"s": [10, 11]}, OVERLAPS, 0.25) == pytest.approx(1.0)


def test_recall_without_targets_is_undefined() -> None:
    assert math.isnan(recall([Detection("s", 0, 0.9)], {"s": []}, OVERLAPS, 0.5))


def test_perfect_class_scores_one() -> None:
    score = score_class([Detection("s", 0, 0.9), Detection("s", 2, 0.8)], {"s": [10, 11]}, OVERLAPS)
    assert score.ap50 == pytest.approx(1.0)
    assert score.rc50 == pytest.approx(1.0)
    assert score.rc25 == pytest.approx(1.0)
    assert score.ar < 1.0


def test_class_without_detections_scores_zero() -> None:
    score = score_class([], {"s": [10]}, OVERLAPS)
    assert score.ap == 0.0
    assert score.rc25 == 0.0


def test_mean_scores_skips_undefined_classes() -> None:
    good = score_class([Detection("s", 0, 0.9)], {"s": [10]}, OVERLAPS)
    undefined = score_class([], {"s": []}, OVERLAPS)
    assert mean_scores([good, undefined]).ap50 == pytest.approx(good.ap50)
