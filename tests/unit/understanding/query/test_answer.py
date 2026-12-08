from scenetiq.domain.query import (
    Constraint,
    ParsedQuery,
    QueryObject,
    QueryParseError,
    Relation,
    Viewer,
)
from scenetiq.domain.scene import Aspect, Caption, FloatArray, Instance
from scenetiq.understanding.query.answer import answer_query
from scenetiq.understanding.query.ranking import Anchor
from tests.support.factories import make_instance, vector
from tests.support.fakes import (
    FakeLabelMatcher,
    FakeQueryEncoder,
    FakeQueryParser,
    FakeTextEncoder,
)

CUP_VECTOR = vector(1.0, 0.0, 0.0)
TABLE_VECTOR = vector(0.0, 1.0, 0.0)


def thing(
    instance_id: int,
    low: tuple[float, float, float],
    high: tuple[float, float, float],
    name: str,
    embedding: FloatArray,
) -> Instance:
    return make_instance(
        instance_id,
        low,
        high,
        embedding=embedding,
        caption=Caption(name, identity=f"A {name}."),
        caption_embeddings={Aspect.IDENTITY: embedding},
    )


TABLE = thing(1, (0.0, -1.0, 0.0), (2.0, 0.0, 2.0), "table", TABLE_VECTOR)
CUP = thing(2, (0.9, -1.2, 0.9), (1.1, -1.0, 1.1), "cup", CUP_VECTOR)
FLOOR_CUP = thing(3, (5.0, -0.2, 5.0), (5.2, 0.0, 5.2), "cup", vector(1.0, 0.1, 0.0))
INSTANCES = [TABLE, CUP, FLOOR_CUP]


def vectors(**extra: list[float]) -> dict[str, FloatArray]:
    known = {"cup": CUP_VECTOR, "table": TABLE_VECTOR}
    known.update({text: vector(*v) for text, v in extra.items()})
    return known


def test_parser_failure_ranks_the_whole_text() -> None:
    known = vectors(**{"a cup please": [1.0, 0.0, 0.0]})
    text_encoder = FakeTextEncoder(known)
    answer = answer_query(
        "a cup please",
        INSTANCES,
        text_encoder,
        FakeQueryEncoder(known),
        FakeQueryParser(QueryParseError("cut off")),
    )
    assert answer.parse_failed
    assert not answer.relations_applied
    assert not answer.relations_stated
    assert text_encoder.calls == ["a cup please"]
    assert answer.matches[0].instance_id == CUP.instance_id


def test_single_object_ranks_the_target_phrase() -> None:
    text_encoder = FakeTextEncoder(vectors())
    parsed = ParsedQuery((QueryObject("a", "cup"),), "a", unsupported=("second",))
    answer = answer_query(
        "the second cup",
        INSTANCES,
        text_encoder,
        FakeQueryEncoder(vectors()),
        FakeQueryParser(parsed),
    )
    assert text_encoder.calls == ["cup"]
    assert answer.unsupported == ("second",)
    assert not answer.parse_failed


def test_several_objects_without_relations_rank_the_whole_text() -> None:
    known = vectors(**{"cup and table": [1.0, 1.0, 0.0]})
    text_encoder = FakeTextEncoder(known)
    parsed = ParsedQuery((QueryObject("a", "cup"), QueryObject("b", "table")), "a")
    answer_query(
        "cup and table", INSTANCES, text_encoder, FakeQueryEncoder(known), FakeQueryParser(parsed)
    )
    assert text_encoder.calls == ["cup and table"]


def test_relations_go_through_spatial_ranking() -> None:
    parsed = ParsedQuery(
        objects=(QueryObject("a", "cup"), QueryObject("b", "table")),
        target="a",
        constraints=(Constraint(Relation.ON, "a", ("b",)),),
    )
    answer = answer_query(
        "the cup on the table",
        INSTANCES,
        FakeTextEncoder(vectors()),
        FakeQueryEncoder(vectors()),
        FakeQueryParser(parsed),
    )
    assert answer.relations_applied
    assert answer.relations_stated
    (match,) = answer.matches
    assert match.instance_id == CUP.instance_id
    assert match.anchors == (Anchor(TABLE.instance_id, "table"),)


def test_every_query_ranks_the_captions_too() -> None:
    parsed = ParsedQuery((QueryObject("a", "cup"),), "a")
    query_encoder = FakeQueryEncoder(vectors())
    answer = answer_query(
        "cup", INSTANCES, FakeTextEncoder(vectors()), query_encoder, FakeQueryParser(parsed)
    )
    assert query_encoder.calls == ["cup"]
    assert [m.instance_id for m in answer.matches] == [CUP.instance_id, FLOOR_CUP.instance_id]
    assert answer.matches[0].caption_aspect is Aspect.IDENTITY


def test_plain_query_returns_every_relevant_instance() -> None:
    cups = [thing(10 + i, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), "cup", CUP_VECTOR) for i in range(8)]
    parsed = ParsedQuery((QueryObject("a", "cup"),), "a")
    answer = answer_query(
        "cup",
        [TABLE, *cups],
        FakeTextEncoder(vectors()),
        FakeQueryEncoder(vectors()),
        FakeQueryParser(parsed),
    )
    assert sorted(m.instance_id for m in answer.matches) == [c.instance_id for c in cups]


WALL = thing(4, (-5.0, -3.0, -1.0), (5.0, 0.0, -0.9), "wall", vector(1.0, 0.05, 0.0))


def ask(parsed: ParsedQuery, instances: list[Instance] = INSTANCES, **kwargs):
    return answer_query(
        "query text",
        instances,
        FakeTextEncoder(vectors()),
        FakeQueryEncoder(vectors()),
        FakeQueryParser(parsed),
        **kwargs,
    )


def test_named_kind_keeps_only_instances_of_that_kind() -> None:
    parsed = ParsedQuery((QueryObject("a", "table", categories=("table",)),), "a")
    assert [m.instance_id for m in ask(parsed).matches] == [TABLE.instance_id]


def test_absent_kind_answers_nothing() -> None:
    parsed = ParsedQuery((QueryObject("a", "cup", categories=("sofa",)),), "a")
    answer = ask(parsed, label_matcher=FakeLabelMatcher({}))
    assert answer.matches == []


def test_matcher_finds_kinds_that_no_label_names() -> None:
    parsed = ParsedQuery((QueryObject("a", "cup", categories=("mug",)),), "a")
    answer = ask(parsed, label_matcher=FakeLabelMatcher({"mug": {"cup"}}))
    assert sorted(m.instance_id for m in answer.matches) == [CUP.instance_id, FLOOR_CUP.instance_id]


def test_named_kind_returns_every_instance_of_it() -> None:
    parsed = ParsedQuery((QueryObject("a", "table", categories=("cup",)),), "a")
    assert len(ask(parsed).matches) == 2


def test_unnamed_kind_leaves_out_walls_floors_and_ceilings() -> None:
    parsed = ParsedQuery((QueryObject("a", "cup"),), "a")
    ids = [m.instance_id for m in ask(parsed, [*INSTANCES, WALL]).matches]
    assert WALL.instance_id not in ids


def test_spatial_query_with_an_absent_anchor_answers_nothing() -> None:
    parsed = ParsedQuery(
        objects=(
            QueryObject("a", "cup", categories=("cup",)),
            QueryObject("b", "table", categories=("sofa",)),
        ),
        target="a",
        constraints=(Constraint(Relation.ON, "a", ("b",)),),
    )
    answer = ask(parsed)
    assert answer.matches == []
    assert answer.relations_applied


def left_of_table() -> ParsedQuery:
    return ParsedQuery(
        objects=(
            QueryObject("a", "cup", categories=("cup",)),
            QueryObject("b", "table", categories=("table",)),
        ),
        target="a",
        constraints=(Constraint(Relation.LEFT_OF, "a", ("b",)),),
    )


def test_viewer_relations_without_a_viewer_are_reported_unsupported() -> None:
    answer = ask(left_of_table())
    assert not answer.relations_applied
    assert answer.relations_stated
    assert answer.unsupported == ("left of (no viewer camera)",)
    assert {m.instance_id for m in answer.matches} == {CUP.instance_id, FLOOR_CUP.instance_id}


def test_viewer_relations_use_the_viewer() -> None:
    looking_back = Viewer((1.0, -1.5, 10.0), (0.0, 0.0, -1.0))
    side_cup = thing(5, (2.0, -0.2, 1.0), (2.2, 0.0, 1.2), "cup", vector(1.0, 0.1, 0.0))
    answer = ask(left_of_table(), [TABLE, side_cup], viewer=looking_back)
    assert answer.relations_applied
    assert [m.instance_id for m in answer.matches] == [side_cup.instance_id]
