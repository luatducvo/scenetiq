import math

import numpy as np
import pytest

from scenetiq.evaluation.overlap import overlap_from_labels
from scenetiq.evaluation.query_metrics import evaluate_answer, mean

OVERLAP = overlap_from_labels(
    np.array([0, 0, 1, 1, 2, 2]), np.array([10, 10, 11, 11, 12, -1]), np.zeros(6, dtype=bool)
)


def test_a_perfect_answer() -> None:
    outcome = evaluate_answer([0, 1], [10, 11], OVERLAP, 0.5)
    assert (outcome.precision, outcome.recall, outcome.f1) == (1.0, 1.0, 1.0)
    assert outcome.top1_hit is True


def test_a_wrong_first_match_and_a_missed_target() -> None:
    outcome = evaluate_answer([2, 0], [10, 11], OVERLAP, 0.5)
    assert outcome.precision == pytest.approx(0.5)
    assert outcome.recall == pytest.approx(0.5)
    assert outcome.f1 == pytest.approx(0.5)
    assert outcome.top1_hit is False


def test_an_unknown_instance_hits_nothing() -> None:
    assert evaluate_answer([99], [10], OVERLAP, 0.5).correct == 0


def test_an_empty_answer() -> None:
    found = evaluate_answer([], [10], OVERLAP, 0.5)
    assert found.rejected
    assert math.isnan(found.precision)
    assert found.f1 == 0.0
    negative = evaluate_answer([], [], OVERLAP, 0.5)
    assert negative.rejected
    assert negative.top1_hit is None
    assert math.isnan(negative.f1)


def test_mean_skips_undefined_values() -> None:
    assert mean([1.0, math.nan, 3.0]) == 2.0
    assert math.isnan(mean([math.nan]))
