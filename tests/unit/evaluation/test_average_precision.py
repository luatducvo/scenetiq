import math

import numpy as np
import pytest

from scenetiq.evaluation.average_precision import Detection, average_precision, summarize
from scenetiq.evaluation.overlap import overlap_from_labels

PRED = np.array([0, 0, 1, 1, 2, 2, 3, 3])
GT = np.array([10, 10, 11, 11, -1, -1, 12, 12])
IGNORE = np.array([False, False, False, False, True, True, False, False])
OVERLAPS = {"s": overlap_from_labels(PRED, GT, IGNORE)}


def test_every_target_found_first_gives_full_ap() -> None:
    dets = [Detection("s", 0, 0.9), Detection("s", 1, 0.8)]
    assert average_precision(dets, {"s": [10, 11]}, OVERLAPS, 0.5) == pytest.approx(1.0)


def test_a_false_positive_ranked_first_lowers_ap() -> None:
    dets = [Detection("s", 3, 0.95), Detection("s", 0, 0.9), Detection("s", 1, 0.8)]
    assert average_precision(dets, {"s": [10, 11]}, OVERLAPS, 0.5) < 1.0


def test_a_missed_target_halves_recall() -> None:
    dets = [Detection("s", 0, 0.9)]
    assert average_precision(dets, {"s": [10, 11]}, OVERLAPS, 0.5) == pytest.approx(0.5)


def test_a_prediction_on_ignored_points_is_skipped() -> None:
    dets = [Detection("s", 2, 0.99), Detection("s", 0, 0.9), Detection("s", 1, 0.8)]
    assert average_precision(dets, {"s": [10, 11]}, OVERLAPS, 0.5) == pytest.approx(1.0)


def test_a_duplicate_counts_as_false_positive() -> None:
    overlaps = {"s": overlap_from_labels(np.array([0, 1]), np.array([10, 10]), np.zeros(2, bool))}
    dets = [Detection("s", 0, 0.9), Detection("s", 1, 0.95)]
    assert average_precision(dets, {"s": [10]}, overlaps, 0.25) == pytest.approx(1.0)
    assert average_precision(dets, {"s": [10]}, overlaps, 0.75) == pytest.approx(0.0)


def test_no_targets_is_undefined() -> None:
    assert math.isnan(average_precision([Detection("s", 0, 1.0)], {"s": []}, OVERLAPS, 0.5))


def test_summarize_reports_three_numbers() -> None:
    summary = summarize([Detection("s", 0, 0.9), Detection("s", 1, 0.8)], {"s": [10, 11]}, OVERLAPS)
    assert summary.ap == pytest.approx(1.0)
    assert summary.ap50 == pytest.approx(1.0)
    assert summary.ap25 == pytest.approx(1.0)
