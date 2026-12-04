from scenetiq.domain.query import (
    Constraint,
    ParsedQuery,
    QueryObject,
    QueryParseError,
    Relation,
)
from scenetiq.domain.scene import Aspect, Caption, FloatArray, Instance
from scenetiq.query.answer import answer_query
from scenetiq.query.ranking import Anchor
from tests.support.factories import make_instance, vector
from tests.support.fakes import FakeQueryEncoder, FakeQueryParser, FakeTextEncoder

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
