from scenetiq.domain.query import (
    Constraint,
    ParsedQuery,
    QueryObject,
    QueryParseError,
    Relation,
)
from scenetiq.domain.scene import Aspect, Caption
from scenetiq.query.answer import answer_query
from scenetiq.query.ranking import Anchor
from tests.support.factories import make_instance, vector
from tests.support.fakes import FakeQueryEncoder, FakeQueryParser, FakeTextEncoder

CUP_VECTOR = vector(1.0, 0.0, 0.0)
TABLE_VECTOR = vector(0.0, 1.0, 0.0)

TABLE = make_instance(1, (0.0, -1.0, 0.0), (2.0, 0.0, 2.0), embedding=TABLE_VECTOR)
CUP = make_instance(2, (0.9, -1.2, 0.9), (1.1, -1.0, 1.1), embedding=CUP_VECTOR)
FLOOR_CUP = make_instance(3, (5.0, -0.2, 5.0), (5.2, 0.0, 5.2), embedding=vector(1.0, 0.1, 0.0))
INSTANCES = [TABLE, CUP, FLOOR_CUP]


def encoder(**extra: list[float]) -> FakeTextEncoder:
    vectors = {"cup": CUP_VECTOR, "table": TABLE_VECTOR}
    vectors.update({text: vector(*v) for text, v in extra.items()})
    return FakeTextEncoder(vectors)


def test_parser_failure_ranks_the_whole_text() -> None:
    text_encoder = encoder(**{"a cup please": [1.0, 0.0, 0.0]})
    answer = answer_query(
        "a cup please",
        5,
        INSTANCES,
        text_encoder,
        FakeQueryEncoder({}),
        FakeQueryParser(QueryParseError("cut off")),
    )
    assert answer.parse_failed
    assert not answer.relations_applied
    assert not answer.relations_stated
    assert text_encoder.calls == ["a cup please"]
    assert answer.matches[0].instance_id == CUP.instance_id


def test_single_object_ranks_the_target_phrase() -> None:
    text_encoder = encoder()
    parsed = ParsedQuery((QueryObject("a", "cup"),), "a", unsupported=("second",))
    answer = answer_query(
        "the second cup", 5, INSTANCES, text_encoder, FakeQueryEncoder({}), FakeQueryParser(parsed)
    )
    assert text_encoder.calls == ["cup"]
    assert answer.unsupported == ("second",)
    assert not answer.parse_failed


def test_several_objects_without_relations_rank_the_whole_text() -> None:
    text_encoder = encoder(**{"cup and table": [1.0, 1.0, 0.0]})
    parsed = ParsedQuery((QueryObject("a", "cup"), QueryObject("b", "table")), "a")
    answer_query(
        "cup and table", 5, INSTANCES, text_encoder, FakeQueryEncoder({}), FakeQueryParser(parsed)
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
        1,
        INSTANCES,
        encoder(),
        FakeQueryEncoder({}),
        FakeQueryParser(parsed),
    )
    assert answer.relations_applied
    assert answer.relations_stated
    (match,) = answer.matches
    assert match.instance_id == CUP.instance_id
    assert match.anchors == (Anchor(TABLE.instance_id, "table"),)


def test_caption_encoder_is_used_only_for_captioned_scenes() -> None:
    parsed = ParsedQuery((QueryObject("a", "cup"),), "a")
    query_encoder = FakeQueryEncoder({"cup": CUP_VECTOR})
    answer_query("cup", 5, INSTANCES, encoder(), query_encoder, FakeQueryParser(parsed))
    assert query_encoder.calls == []

    captioned = make_instance(
        9,
        embedding=CUP_VECTOR,
        caption=Caption("cup", identity="A cup."),
        caption_embeddings={Aspect.IDENTITY: CUP_VECTOR},
    )
    answer = answer_query(
        "cup", 5, [*INSTANCES, captioned], encoder(), query_encoder, FakeQueryParser(parsed)
    )
    assert query_encoder.calls == ["cup"]
    assert [m.instance_id for m in answer.matches] == [CUP.instance_id, 9, FLOOR_CUP.instance_id]
