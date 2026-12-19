import itertools

import numpy as np
import pytest

from scenetiq.application.grounding.query import relation_solver as spatial
from scenetiq.application.grounding.query.relation_solver import (
    RELATION_SCORES,
    RelationContext,
    UnsupportedRelationError,
    above,
    apply_candidate_margin,
    behind,
    below,
    between,
    box_gap,
    far_from,
    in_front_of,
    inside,
    largest,
    left_of,
    lowest,
    near,
    nearest_to,
    on,
    ordering_score,
    right_of,
    run_spatial_query,
    scene_extent,
    smallest,
    solve,
    tallest,
    under,
    viewer_axes,
)
from scenetiq.domain.camera import Viewer
from scenetiq.domain.instance import Aspect
from scenetiq.domain.query import Anchor, Constraint, Match, ParsedQuery, QueryObject, Relation
from tests.support.factories import make_instance

TABLE = make_instance(1, (0.0, -1.0, 0.0), (2.0, 0.0, 2.0))
CUP = make_instance(2, (0.9, -1.2, 0.9), (1.1, -1.0, 1.1))
FLOOR_CUP = make_instance(3, (5.0, -0.2, 5.0), (5.2, 0.0, 5.2))
FLOATING_CUP = make_instance(4, (0.9, -3.2, 0.9), (1.1, -3.0, 1.1))
EXTENT = scene_extent([TABLE, CUP, FLOOR_CUP, FLOATING_CUP])
FALLOFF = 0.1
LOOKING_ALONG_Z = Viewer((0.0, -1.5, 0.0), (0.0, 0.3, 1.0))


def test_scene_extent_is_the_diagonal_of_all_boxes() -> None:
    first = make_instance(1, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    second = make_instance(2, (2.0, 2.0, 2.0), (3.0, 3.0, 3.0))
    assert scene_extent([first, second]) == pytest.approx(np.sqrt(27.0))
    assert scene_extent([]) == 0.0


def test_box_gap() -> None:
    assert box_gap(TABLE, CUP) == 0.0
    assert box_gap(TABLE, FLOOR_CUP) == pytest.approx(np.hypot(3.0, 3.0))


def test_on_and_under() -> None:
    assert on(CUP, TABLE, EXTENT, FALLOFF) == pytest.approx(1.0)
    assert under(TABLE, CUP, EXTENT, FALLOFF) == pytest.approx(1.0)
    assert on(TABLE, CUP, EXTENT, FALLOFF) == 0.0
    assert on(FLOOR_CUP, TABLE, EXTENT, FALLOFF) == 0.0
    assert on(FLOATING_CUP, TABLE, EXTENT, FALLOFF) < 0.5


def test_above_and_below() -> None:
    assert above(FLOATING_CUP, TABLE, EXTENT, FALLOFF) == pytest.approx(1.0)
    assert below(TABLE, FLOATING_CUP, EXTENT, FALLOFF) == pytest.approx(1.0)
    assert above(TABLE, FLOATING_CUP, EXTENT, FALLOFF) == 0.0
    assert above(FLOOR_CUP, TABLE, EXTENT, FALLOFF) == 0.0


def test_near_and_far_from() -> None:
    assert near(CUP, TABLE, EXTENT, FALLOFF) == 1.0
    assert far_from(CUP, TABLE, EXTENT, FALLOFF) == 0.0
    assert near(FLOOR_CUP, TABLE, EXTENT, FALLOFF) < 0.1
    assert far_from(FLOOR_CUP, TABLE, EXTENT, FALLOFF) > 0.9


def test_between() -> None:
    left = make_instance(1, (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    right = make_instance(2, (3.0, 0.0, 0.0), (5.0, 0.0, 0.0))
    middle = make_instance(3, (1.0, 0.0, 0.0), (3.0, 0.0, 0.0))
    aside = make_instance(4, (1.0, 5.0, 0.0), (3.0, 5.0, 0.0))
    assert between(middle, left, right, FALLOFF) == 1.0
    assert between(aside, left, right, FALLOFF) < 0.01
    assert between(middle, left, left, FALLOFF) == 0.0


def test_ordering_relations() -> None:
    small = make_instance(1, (0.0, -1.0, 0.0), (1.0, 0.0, 1.0))
    big = make_instance(2, (0.0, -3.0, 0.0), (2.0, -1.0, 2.0))
    candidates = [small, big]
    assert largest(big, candidates) == 1.0
    assert largest(small, candidates) == 0.0
    assert smallest(small, candidates) == 1.0
    assert tallest(big, candidates) == 1.0
    assert lowest(small, candidates) == 1.0
    assert lowest(big, candidates) == 0.0


def test_ordering_score_of_a_single_candidate() -> None:
    assert ordering_score(CUP, [CUP], lambda _: 1.0, highest_first=True) == 1.0


def test_every_relation_scores_between_zero_and_one() -> None:
    rng = np.random.default_rng(0)
    instances = []
    for i in range(6):
        low = rng.uniform(-3.0, 3.0, 3)
        instances.append(make_instance(i, low, low + rng.uniform(0.0, 2.0, 3)))
    extent = scene_extent(instances)
    for relation, score in RELATION_SCORES.items():
        for chosen in itertools.permutations(instances, 1 + relation.anchor_count):
            context = RelationContext(
                chosen[0], chosen[1:], instances, extent, FALLOFF, LOOKING_ALONG_Z
            )
            assert 0.0 <= score(context) <= 1.0, relation


def test_solve_ranks_assignments_and_skips_reused_instances() -> None:
    on_table = Constraint(Relation.ON, "a", ("b",))
    assignments = solve(
        {"a": [FLOOR_CUP, TABLE, CUP], "b": [TABLE]}, [on_table], "a", EXTENT, FALLOFF
    )
    assert [a.instances["a"].instance_id for a in assignments] == [CUP.instance_id, 3]
    assert assignments[0].score == pytest.approx(1.0)
    assert assignments[0].instances["b"] is TABLE


def test_solve_refuses_relations_without_a_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(spatial.RELATION_SCORES, Relation.NEAR)
    with pytest.raises(UnsupportedRelationError, match="near"):
        solve(
            {"a": [CUP], "b": [TABLE]},
            [Constraint(Relation.NEAR, "a", ("b",))],
            "a",
            EXTENT,
            FALLOFF,
        )


def test_candidate_margin() -> None:
    shortlist = [
        Match(1, 1.0, 0.90, 0.0, Aspect.IDENTITY),
        Match(2, 0.9, 0.86, 0.0, Aspect.IDENTITY),
        Match(3, 0.8, 0.50, 0.8, Aspect.IDENTITY),
        Match(4, 0.7, 0.50, 0.6, Aspect.IDENTITY),
    ]
    kept = apply_candidate_margin(shortlist, caption_margin=0.1, image_margin=0.05)
    assert [m.instance_id for m in kept] == [1, 2, 3]
    assert apply_candidate_margin(shortlist[3:], 0.1, 0.05) == shortlist[3:]
    assert apply_candidate_margin([], 0.1, 0.05) == []


def cup_on_table() -> ParsedQuery:
    return ParsedQuery(
        objects=(QueryObject("a", "cup"), QueryObject("b", "table")),
        target="a",
        constraints=(Constraint(Relation.ON, "a", ("b",)),),
    )


def test_spatial_query_returns_the_match_with_its_anchors() -> None:
    rankings = {
        "cup": [
            Match(FLOOR_CUP.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY),
            Match(CUP.instance_id, 0.9, 0.88, 0.0, Aspect.IDENTITY),
        ],
        "table": [Match(TABLE.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY)],
    }
    matches = run_spatial_query(
        [TABLE, CUP, FLOOR_CUP], cup_on_table(), {"a": rankings["cup"], "b": rankings["table"]}
    )
    assert matches is not None
    (match,) = matches
    assert match.instance_id == CUP.instance_id
    assert match.score == pytest.approx(0.9)
    assert match.image_score == 0.88
    assert match.anchors == (Anchor(TABLE.instance_id, "table"),)


def test_spatial_query_without_any_assignment() -> None:
    parsed = ParsedQuery(
        objects=(QueryObject("a", "cup"), QueryObject("b", "mug")),
        target="a",
        constraints=(Constraint(Relation.NEAR, "a", ("b",)),),
    )
    only_cup = [Match(CUP.instance_id, 1.0, 0.9, 0.0, Aspect.IDENTITY)]
    assert run_spatial_query([CUP], parsed, {"a": only_cup, "b": only_cup}) is None


def test_spatial_query_keeps_every_target_that_fits_the_relations() -> None:
    cups = [
        make_instance(10 + i, (0.2 * i, -1.2, 0.5), (0.2 * i + 0.1, -1.0, 0.6)) for i in range(8)
    ]
    rankings = {
        "a": [Match(c.instance_id, 1.0, 0.9, 0.0, Aspect.IDENTITY) for c in cups],
        "b": [Match(TABLE.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY)],
    }
    matches = run_spatial_query([TABLE, *cups], cup_on_table(), rankings)
    assert matches is not None
    assert sorted(m.instance_id for m in matches) == [c.instance_id for c in cups]


def test_spatial_query_drops_targets_far_below_the_best_relation_score() -> None:
    rankings = {
        "cup": [
            Match(FLOATING_CUP.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY),
            Match(CUP.instance_id, 0.9, 0.88, 0.0, Aspect.IDENTITY),
        ],
        "table": [Match(TABLE.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY)],
    }
    matches = run_spatial_query(
        [TABLE, CUP, FLOATING_CUP],
        cup_on_table(),
        {"a": rankings["cup"], "b": rankings["table"]},
    )
    assert matches is not None
    assert [m.instance_id for m in matches] == [CUP.instance_id]


def test_spatial_query_where_no_target_fits_the_relations() -> None:
    rankings = {
        "cup": [Match(FLOOR_CUP.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY)],
        "table": [Match(TABLE.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY)],
    }
    assert (
        run_spatial_query(
            [TABLE, FLOOR_CUP], cup_on_table(), {"a": rankings["cup"], "b": rankings["table"]}
        )
        is None
    )


def test_ordering_by_size_uses_box_volume_before_point_counts() -> None:
    small_box = make_instance(1, (0.0, -1.0, 0.0), (1.0, 0.0, 1.0))
    big_box = make_instance(2, (0.0, -3.0, 0.0), (2.0, -1.0, 2.0))
    twin = make_instance(3, (5.0, -1.0, 0.0), (6.0, 0.0, 1.0))
    small_box.point_count, big_box.point_count, twin.point_count = 500, 100, 900
    assert largest(big_box, [small_box, big_box]) == 1.0
    assert smallest(small_box, [small_box, big_box]) == 1.0
    assert largest(twin, [small_box, twin]) == 1.0


def test_nearest_breaks_box_gap_ties_by_centre_distance() -> None:
    anchor = make_instance(1, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    close = make_instance(2, (1.0, 0.0, 0.0), (1.2, 1.0, 1.0))
    wide = make_instance(3, (1.0, 0.0, 0.0), (3.0, 1.0, 1.0))
    assert box_gap(close, anchor) == box_gap(wide, anchor) == 0.0
    assert nearest_to(close, anchor, [close, wide]) == 1.0
    assert nearest_to(wide, anchor, [close, wide]) == 0.0


def test_inside_is_the_share_of_the_subject_in_the_anchor() -> None:
    shelf = make_instance(1, (0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    book = make_instance(2, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0))
    half = make_instance(3, (1.5, 0.5, 0.5), (2.5, 1.0, 1.0))
    away = make_instance(4, (5.0, 5.0, 5.0), (6.0, 6.0, 6.0))
    assert inside(book, shelf) == pytest.approx(1.0)
    assert inside(half, shelf) == pytest.approx(0.5)
    assert inside(away, shelf) == 0.0
    assert inside(shelf, book) == pytest.approx(0.125 / 8.0)


def test_viewer_axes_are_level_and_follow_the_camera() -> None:
    axes = viewer_axes(LOOKING_ALONG_Z)
    assert axes is not None
    right, ahead = axes
    assert right == pytest.approx([1.0, 0.0, 0.0])
    assert ahead == pytest.approx([0.0, 0.0, 1.0])
    assert viewer_axes(Viewer((0.0, 0.0, 0.0), (0.0, -1.0, 0.0))) is None


ANCHOR = make_instance(1, (0.0, -1.0, 4.0), (1.0, 0.0, 5.0))
TO_THE_RIGHT = make_instance(2, (1.0, -1.0, 4.0), (2.0, 0.0, 5.0))
IN_FRONT = make_instance(3, (0.0, -1.0, 3.0), (1.0, 0.0, 4.0))
DIRECTION_EXTENT = scene_extent([ANCHOR, TO_THE_RIGHT, IN_FRONT])


def test_left_and_right_as_the_viewer_sees_them() -> None:
    args = (LOOKING_ALONG_Z, DIRECTION_EXTENT, FALLOFF)
    assert right_of(TO_THE_RIGHT, ANCHOR, *args) > 0.5
    assert left_of(TO_THE_RIGHT, ANCHOR, *args) == 0.0
    assert left_of(ANCHOR, TO_THE_RIGHT, *args) > 0.5
    assert right_of(IN_FRONT, ANCHOR, *args) == 0.0
    turned = Viewer((0.0, -1.5, 9.0), (0.0, 0.0, -1.0))
    assert left_of(TO_THE_RIGHT, ANCHOR, turned, DIRECTION_EXTENT, FALLOFF) > 0.5


def test_in_front_of_is_closer_to_the_viewer() -> None:
    args = (LOOKING_ALONG_Z, DIRECTION_EXTENT, FALLOFF)
    assert in_front_of(IN_FRONT, ANCHOR, *args) > 0.5
    assert behind(IN_FRONT, ANCHOR, *args) == 0.0
    assert behind(ANCHOR, IN_FRONT, *args) > 0.5
    assert in_front_of(TO_THE_RIGHT, ANCHOR, *args) == 0.0


def test_viewer_relations_score_zero_without_a_viewer() -> None:
    assert right_of(TO_THE_RIGHT, ANCHOR, None, DIRECTION_EXTENT, FALLOFF) == 0.0


def test_solve_weighs_assignments_by_phrase_scores() -> None:
    cup = make_instance(1, (1.0, 0.0, 0.0), (1.2, 0.2, 0.2))
    shelf = make_instance(2, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    desk = make_instance(3, (1.2, 0.0, 0.0), (2.0, 1.0, 1.0))
    near_it = Constraint(Relation.NEAR, "a", ("b",))
    (best,) = solve(
        {"a": [cup], "b": [shelf, desk]},
        [near_it],
        "a",
        EXTENT,
        FALLOFF,
        {"b": {shelf.instance_id: 0.2, desk.instance_id: 1.0}},
    )
    assert best.instances["b"] is desk
    assert best.score == pytest.approx(1.0)


def test_spatial_query_without_anchor_candidates_is_not_applied() -> None:
    rankings = {"a": [Match(CUP.instance_id, 1.0, 0.9, 0.0, Aspect.IDENTITY)], "b": []}
    assert run_spatial_query([TABLE, CUP], cup_on_table(), rankings) is None


def test_spatial_query_returns_nothing_when_the_target_has_no_candidate() -> None:
    rankings = {"a": [], "b": [Match(TABLE.instance_id, 1.0, 0.9, 0.0, Aspect.IDENTITY)]}
    assert run_spatial_query([TABLE, CUP], cup_on_table(), rankings) == []


def test_spatial_query_cuts_unnamed_targets_by_phrase_score() -> None:
    cups = [
        make_instance(10 + i, (0.2 * i, -1.2, 0.5), (0.2 * i + 0.1, -1.0, 0.6)) for i in range(3)
    ]
    ranked = [
        Match(c.instance_id, score, 0.9, 0.0, Aspect.IDENTITY)
        for c, score in zip(cups, (1.0, 0.6, 0.3), strict=True)
    ]
    table = [Match(TABLE.instance_id, 1.0, 0.9, 0.0, Aspect.IDENTITY)]
    matches = run_spatial_query([TABLE, *cups], cup_on_table(), {"a": ranked, "b": table})
    assert matches is not None
    assert [m.instance_id for m in matches] == [10, 11]
    assert [m.score for m in matches] == pytest.approx([1.0, 0.6])


def test_leftmost_rightmost_and_middle_follow_the_viewer() -> None:
    row = [make_instance(20 + i, (float(i), -1.0, 3.0), (i + 0.5, 0.0, 3.5)) for i in range(3)]
    assert spatial.leftmost(row[0], row, LOOKING_ALONG_Z) == 1.0
    assert spatial.rightmost(row[2], row, LOOKING_ALONG_Z) == 1.0
    assert spatial.rightmost(row[1], row, LOOKING_ALONG_Z, 2) == 1.0
    assert spatial.middle(row[1], row, LOOKING_ALONG_Z) == 1.0
    assert spatial.middle(row[0], row, LOOKING_ALONG_Z) == 0.0
    assert spatial.leftmost(row[0], row, None) == 0.0


def test_ordinals_pick_the_nth_of_an_ordering() -> None:
    boxes = [make_instance(30 + i, (0.0, 0.0, 0.0), (1.0 + i, 1.0, 1.0)) for i in range(3)]
    assert largest(boxes[1], boxes, 2) == 1.0
    assert largest(boxes[2], boxes, 2) == 0.5
    assert smallest(boxes[1], boxes, 2) == 1.0


def test_default_viewer_is_the_camera_aimed_closest_at_the_point() -> None:
    ahead = Viewer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    sideways = Viewer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    point = np.array([0.2, 0.0, 5.0])
    assert spatial.default_viewer(point, [sideways, ahead]) is ahead
    assert spatial.default_viewer(np.array([0.0, 0.0, -5.0]), [ahead]) is None


def test_solve_judges_viewer_relations_from_a_default_camera() -> None:
    left_cup = make_instance(30, (-1.0, -1.2, 0.9), (-0.8, -1.0, 1.1))
    right_cup = make_instance(31, (2.8, -1.2, 0.9), (3.0, -1.0, 1.1))
    constraint = Constraint(Relation.LEFT_OF, "a", ("b",))
    candidates = {"a": [right_cup, left_cup], "b": [TABLE]}
    assert solve(candidates, (constraint,), "a", EXTENT, FALLOFF)[0].score == 0.0
    best = solve(candidates, (constraint,), "a", EXTENT, FALLOFF, viewers=[LOOKING_ALONG_Z])[0]
    assert best.instances["a"] is left_cup
    assert best.score > 0.0
