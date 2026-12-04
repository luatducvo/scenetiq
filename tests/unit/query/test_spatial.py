import itertools

import numpy as np
import pytest

from scenetiq.domain.query import Constraint, ParsedQuery, QueryObject, Relation
from scenetiq.domain.scene import Aspect
from scenetiq.query import spatial
from scenetiq.query.ranking import Anchor, Match
from scenetiq.query.spatial import (
    RELATION_SCORES,
    RelationContext,
    UnsupportedRelationError,
    above,
    apply_candidate_margin,
    below,
    between,
    box_gap,
    far_from,
    largest,
    lowest,
    near,
    on,
    ordering_score,
    run_spatial_query,
    scene_extent,
    smallest,
    solve,
    tallest,
    under,
)
from tests.support.factories import make_instance

TABLE = make_instance(1, (0.0, -1.0, 0.0), (2.0, 0.0, 2.0))
CUP = make_instance(2, (0.9, -1.2, 0.9), (1.1, -1.0, 1.1))
FLOOR_CUP = make_instance(3, (5.0, -0.2, 5.0), (5.2, 0.0, 5.2))
FLOATING_CUP = make_instance(4, (0.9, -3.2, 0.9), (1.1, -3.0, 1.1))
EXTENT = scene_extent([TABLE, CUP, FLOOR_CUP, FLOATING_CUP])
FALLOFF = 0.1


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
            context = RelationContext(chosen[0], chosen[1:], instances, extent, FALLOFF)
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
        [TABLE, CUP, FLOOR_CUP],
        cup_on_table(),
        lambda wanted, _: rankings[wanted.phrase],
    )
    assert matches is not None
    (match,) = matches
    assert match.instance_id == CUP.instance_id
    assert match.score == pytest.approx(1.0)
    assert match.image_score == 0.88
    assert match.anchors == (Anchor(TABLE.instance_id, "table"),)


def test_spatial_query_without_any_assignment() -> None:
    parsed = ParsedQuery(
        objects=(QueryObject("a", "cup"), QueryObject("b", "mug")),
        target="a",
        constraints=(Constraint(Relation.NEAR, "a", ("b",)),),
    )
    only_cup = [Match(CUP.instance_id, 1.0, 0.9, 0.0, Aspect.IDENTITY)]
    assert run_spatial_query([CUP], parsed, lambda _, __: only_cup) is None


def test_spatial_query_keeps_every_target_that_fits_the_relations() -> None:
    cups = [
        make_instance(10 + i, (0.2 * i, -1.2, 0.5), (0.2 * i + 0.1, -1.0, 0.6)) for i in range(8)
    ]
    rankings = {
        "cup": [
            Match(c.instance_id, 1.0 - 0.1 * i, 0.9 - 0.1 * i, 0.0, Aspect.IDENTITY)
            for i, c in enumerate(cups)
        ],
        "table": [Match(TABLE.instance_id, 1.0, 0.90, 0.0, Aspect.IDENTITY)],
    }
    asked: dict[str, int | None] = {}

    def rank(wanted: QueryObject, depth: int | None) -> list[Match]:
        asked[wanted.phrase] = depth
        return rankings[wanted.phrase]

    matches = run_spatial_query([TABLE, *cups], cup_on_table(), rank)
    assert matches is not None
    assert asked["cup"] is None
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
        [TABLE, CUP, FLOATING_CUP], cup_on_table(), lambda wanted, _: rankings[wanted.phrase]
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
            [TABLE, FLOOR_CUP], cup_on_table(), lambda wanted, _: rankings[wanted.phrase]
        )
        is None
    )
