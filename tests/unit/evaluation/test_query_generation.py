import numpy as np
import pytest

from scenetiq.evaluation.eval_query import EvalQuery
from scenetiq.evaluation.query_generation import build_queries
from scenetiq.evaluation.query_vocabulary import (
    QueryGroup,
    color_name,
    frequency_band,
    normalize_name,
)
from scenetiq.evaluation.truth_relations import (
    TruthObject,
    TruthView,
    is_above,
    is_behind,
    is_between,
    is_far_from,
    is_in_front_of,
    is_inside,
    is_left,
    is_near,
    is_next_to,
    is_on,
    is_right,
    is_under,
)

BENCHMARK = ["table", "chair", "cup", "box", "monitor", "sofa", "cabinet", "book"]


def _object(object_id: int, name: str, low: tuple, high: tuple, color: str = "gray") -> TruthObject:
    return TruthObject(object_id, name, low, high, color)


TABLE = _object(1, "table", (0.0, 0.0, 0.0), (2.0, 1.0, 0.75), "brown")
CUP_ON = _object(2, "cup", (0.5, 0.3, 0.75), (0.6, 0.4, 0.85), "white")
CUP_OFF = _object(3, "cup", (4.0, 4.0, 0.9), (4.1, 4.1, 1.0), "red")
BOX_UNDER = _object(4, "box", (0.8, 0.2, 0.0), (1.2, 0.6, 0.3))
BOX_FAR = _object(5, "box", (5.0, 5.0, 0.0), (6.5, 6.5, 1.5))
SCENE = [TABLE, CUP_ON, CUP_OFF, BOX_UNDER, BOX_FAR]
LOOKING_ALONG_Y = TruthView(
    np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 5.0], [0, 0, 0, 1.0]])
)


def test_color_name_bins() -> None:
    assert color_name([250, 250, 250]) == "white"
    assert color_name([10, 10, 10]) == "black"
    assert color_name([128, 128, 128]) == "gray"
    assert color_name([220, 30, 30]) == "red"
    assert color_name([30, 60, 220]) == "blue"
    assert color_name([40, 180, 60]) == "green"


def test_frequency_band_splits_the_benchmark_in_thirds() -> None:
    assert frequency_band("table", BENCHMARK) == "head"
    assert frequency_band("box", BENCHMARK) == "common"
    assert frequency_band("book", BENCHMARK) == "tail"
    assert frequency_band("lamp", BENCHMARK) == "other"


def test_normalize_name_joins_spelling_variants() -> None:
    assert normalize_name("book shelf") == normalize_name("bookshelf")
    assert normalize_name("books") == normalize_name("book")


def test_vertical_relations_tell_contact_from_height() -> None:
    lamp = _object(9, "lamp", (0.8, 0.3, 1.8), (1.0, 0.5, 2.0))
    assert is_above(lamp, TABLE)
    assert not is_on(lamp, TABLE)
    assert is_on(CUP_ON, TABLE)
    assert is_above(CUP_ON, TABLE)
    assert not is_on(CUP_OFF, TABLE)
    assert is_under(BOX_UNDER, TABLE)
    assert not is_under(BOX_FAR, TABLE)
    assert not is_above(BOX_UNDER, TABLE)


def test_proximity_relations() -> None:
    chair = _object(9, "chair", (2.1, 0.0, 0.0), (2.6, 0.5, 0.9))
    assert is_next_to(chair, TABLE)
    assert is_near(chair, TABLE)
    assert not is_far_from(chair, TABLE)
    assert is_far_from(BOX_FAR, TABLE)


def test_inside_needs_a_container() -> None:
    cabinet = _object(9, "cabinet", (0.0, 0.0, 0.0), (1.0, 1.0, 2.0))
    book = _object(10, "book", (0.2, 0.2, 0.5), (0.4, 0.3, 0.8))
    assert is_inside(book, cabinet)
    assert not is_inside(book, _object(11, "table", (0.0, 0.0, 0.0), (1.0, 1.0, 2.0)))


def test_between_two_anchors() -> None:
    left = _object(9, "chair", (0.0, 0.0, 0.0), (0.4, 0.4, 0.9))
    right = _object(10, "sofa", (3.0, 0.0, 0.0), (3.4, 0.4, 0.9))
    middle = _object(11, "box", (1.5, 0.0, 0.0), (1.9, 0.4, 0.4))
    assert is_between(middle, left, right)
    assert not is_between(BOX_FAR, left, right)


def test_viewer_relations_follow_the_reference_view() -> None:
    anchor = _object(9, "chair", (0.0, 0.0, 0.0), (0.4, 0.4, 0.9))
    left = _object(10, "box", (-1.4, 0.0, 0.0), (-1.0, 0.4, 0.4))
    far = _object(11, "box", (0.0, 2.0, 0.0), (0.4, 2.4, 0.4))
    assert is_left(left, anchor, LOOKING_ALONG_Y)
    assert not is_right(left, anchor, LOOKING_ALONG_Y)
    assert is_behind(far, anchor, LOOKING_ALONG_Y)
    assert is_in_front_of(anchor, far, LOOKING_ALONG_Y)
    assert not is_left(left, anchor, None)


def test_build_queries_fills_the_four_groups() -> None:
    queries = build_queries(SCENE, ["table", "cup", "box", "wall"], BENCHMARK, 2, seed=0)
    by_text = {(q.group, q.text): q for q in queries}
    assert by_text[(QueryGroup.SEMANTIC, "cup")].targets == (2, 3)
    assert by_text[(QueryGroup.SEMANTIC, "cup")].kind == "name"
    assert by_text[(QueryGroup.SEMANTIC, "mug")].kind == "synonym"
    assert by_text[(QueryGroup.ATTRIBUTE, "the red cup")].targets == (3,)
    assert by_text[(QueryGroup.ATTRIBUTE, "the large box")].targets == (5,)
    assert by_text[(QueryGroup.SPATIAL, "the cup on the table")].targets == (2,)
    assert by_text[(QueryGroup.SPATIAL, "the cup on top of the table")].kind == "on_top_of"
    assert by_text[(QueryGroup.SPATIAL, "the box under the table")].targets == (4,)
    assert by_text[(QueryGroup.SPATIAL, "the box under the table")].family == "vertical"
    absent = [q for q in queries if q.kind == "absent"]
    assert len(absent) == 2
    assert all(q.targets == () and q.multiplicity == "none" for q in absent)


def test_compositional_queries_need_both_parts() -> None:
    red_on = _object(6, "cup", (1.2, 0.3, 0.75), (1.3, 0.4, 0.85), "red")
    scene = [*SCENE, red_on]
    queries = build_queries(scene, ["table", "cup", "box"], BENCHMARK, 0, seed=0)
    found = {q.text: q for q in queries if q.group is QueryGroup.COMPOSITIONAL}
    assert found["the red cup on the table"].targets == (6,)
    assert found["the red cup on the table"].kind == "attribute+spatial"
    assert "the white cup on the table" not in found


def test_negatives_skip_names_that_share_a_word_with_a_present_label() -> None:
    queries = build_queries([], ["office chair"], ["chair", "sofa"], 5, seed=0)
    assert [q.text for q in queries] == ["sofa"]


def test_eval_query_round_trips_through_json() -> None:
    query = EvalQuery(
        "spatial:on:x", "the cup on the table", QueryGroup.SPATIAL, "on", (2,), ("cup",), (1,)
    )
    assert EvalQuery.from_json(query.to_json()) == query
    assert query.multiplicity == "unique"


def test_eval_query_refuses_a_kind_from_another_group() -> None:
    raw = {"query_id": "x", "text": "x", "group": "attribute", "kind": "on", "targets": []}
    with pytest.raises(ValueError, match="not a kind"):
        EvalQuery.from_json(raw)


def test_eval_query_keeps_its_viewer_through_json() -> None:
    viewer = ((1.0, 2.0, 1.5), (0.0, 1.0, 0.0))
    query = EvalQuery(
        "spatial:left:x",
        "the box left of the chair",
        QueryGroup.SPATIAL,
        "left",
        (10,),
        viewer=viewer,
    )
    assert query.to_json()["viewer"] == {"position": [1.0, 2.0, 1.5], "forward": [0.0, 1.0, 0.0]}
    assert EvalQuery.from_json(query.to_json()) == query


def test_view_pose_is_the_camera_centre_and_optical_axis() -> None:
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    cam_to_world[:3, 3] = [1.0, 2.0, 3.0]
    position, forward = TruthView(np.linalg.inv(cam_to_world)).pose()
    assert position == pytest.approx((1.0, 2.0, 3.0))
    assert forward == pytest.approx((0.0, 1.0, 0.0))
