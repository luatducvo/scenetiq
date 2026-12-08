import math

import numpy as np
import pytest

from scenetiq.evaluation.referit import (
    NR3D_SPLITS,
    SCANREFER_SPLITS,
    accuracy_by_split,
    box_from_points,
    box_hits,
    box_iou,
    multiplicity,
    nr3d_tags,
    parse_stimulus,
    parse_tokens,
    scanrefer_class,
)


def test_box_from_points_is_the_axis_aligned_min_max() -> None:
    box = box_from_points([[0, 1, 2], [3, -1, 5]])
    assert box is not None
    assert box[0].tolist() == [0, -1, 2]
    assert box[1].tolist() == [3, 1, 5]
    assert box_from_points(np.zeros((0, 3))) is None


def test_box_iou_of_identical_overlapping_and_disjoint_boxes() -> None:
    unit = (np.zeros(3), np.ones(3))
    shifted = (np.array([0.5, 0.0, 0.0]), np.array([1.5, 1.0, 1.0]))
    far = (np.full(3, 5.0), np.full(3, 6.0))
    assert box_iou(unit, unit) == pytest.approx(1.0)
    assert box_iou(unit, shifted) == pytest.approx(0.5 / 1.5)
    assert box_iou(unit, far) == 0.0


def test_box_hits_counts_a_missing_prediction_as_wrong() -> None:
    assert box_hits([0.3, 0.2, None, 0.5], 0.25) == [True, False, False, True]


def test_scanrefer_class_maps_the_18_classes_and_everything_else_to_others() -> None:
    assert scanrefer_class(5) == "chair"
    assert scanrefer_class(36) == "bathtub"
    assert scanrefer_class(39) == "others"
    assert scanrefer_class(1) == "others"


def test_multiplicity_is_unique_when_one_object_has_the_target_class() -> None:
    classes = {0: "chair", 1: "chair", 2: "bed", 3: "others"}
    assert multiplicity(classes, 2) == "unique"
    assert multiplicity(classes, 0) == "multiple"
    assert multiplicity(classes, 3) == "unique"
    with pytest.raises(KeyError):
        multiplicity(classes, 9)


def test_parse_stimulus_reads_the_target_and_distractors() -> None:
    stimulus = parse_stimulus("scene0525_00-coffee_table-3-4-1-7")
    assert stimulus.scene == "scene0525_00"
    assert stimulus.label == "coffee_table"
    assert stimulus.n_objects == 3
    assert stimulus.target_id == 4
    assert stimulus.distractor_ids == (1, 7)
    assert parse_stimulus("scene0001_00-bed-1-3").distractor_ids == ()
    with pytest.raises(ValueError):
        parse_stimulus("scene0001_00-bed")
    with pytest.raises(ValueError):
        parse_stimulus("scene0001_00-bed-x-3-4")


def test_parse_tokens_reads_a_list_repr_or_plain_text() -> None:
    assert parse_tokens("['The', 'bed', 'left']") == ["the", "bed", "left"]
    assert parse_tokens("The bed left") == ["the", "bed", "left"]


def test_nr3d_tags_split_easy_hard_and_view_dependence() -> None:
    assert nr3d_tags(2, ["the", "bed"]) == ("easy", "view_indep")
    assert nr3d_tags(3, ["the", "bed", "on", "the", "left"]) == ("hard", "view_dep")
    assert nr3d_tags(5, ["facing", "the", "wall"]) == ("hard", "view_dep")
    assert nr3d_tags(2, ["leftover", "bed"]) == ("easy", "view_indep")


def test_accuracy_by_split_for_scanrefer() -> None:
    hits = [True, False, True, True]
    tags = [("unique",), ("unique",), ("multiple",), ("multiple",)]
    scores = accuracy_by_split(hits, tags, SCANREFER_SPLITS)
    assert scores["Overall"].count == 4
    assert scores["Overall"].value == pytest.approx(0.75)
    assert scores["Unique"].value == pytest.approx(0.5)
    assert scores["Multiple"].value == pytest.approx(1.0)


def test_accuracy_by_split_for_nr3d_leaves_empty_splits_nan() -> None:
    scores = accuracy_by_split(
        [True, False], [("easy", "view_dep"), ("easy", "view_dep")], NR3D_SPLITS
    )
    assert scores["Easy"].value == pytest.approx(0.5)
    assert scores["View-dep"].count == 2
    assert scores["Hard"].count == 0
    assert math.isnan(scores["Hard"].value)
    assert math.isnan(scores["View-indep"].value)


def test_accuracy_by_split_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        accuracy_by_split([True], [], SCANREFER_SPLITS)
