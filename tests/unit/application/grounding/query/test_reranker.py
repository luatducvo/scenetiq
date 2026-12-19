import io
import json

from PIL import Image

from scenetiq.application.grounding.query.reranker import (
    NONE_CHOICE,
    VLMReranker,
    choice_schema,
    read_choice,
    wants_rerank,
)
from scenetiq.domain.query import Constraint, ParsedQuery, QueryObject, Relation
from tests.support.fakes import FakeGenerator


def jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_choice_schema_lists_every_number_and_none() -> None:
    assert choice_schema(3)["properties"]["choice"]["enum"] == ["1", "2", "3", NONE_CHOICE]


def test_reads_a_choice_as_an_index() -> None:
    assert read_choice('{"choice":"2"}', 3) == 1
    assert read_choice('{"choice":"none"}', 3) is None
    assert read_choice('{"choice":"4"}', 3) is None
    assert read_choice("cut off", 3) is None


def test_only_queries_that_say_more_than_a_kind_are_reranked() -> None:
    chair = QueryObject("a", "chair", categories=("chair",))
    table = QueryObject("b", "table", categories=("table",))
    assert not wants_rerank(ParsedQuery((chair,), "a"))
    assert wants_rerank(None)
    assert wants_rerank(ParsedQuery((QueryObject("a", "black chair", categories=("chair",)),), "a"))
    near = Constraint(Relation.NEAR, "a", ("b",))
    assert wants_rerank(ParsedQuery((chair, table), "a", (near,)))
    assert wants_rerank(ParsedQuery((chair,), "a", unsupported=("in the kitchen",)))


def test_the_reranker_shows_numbered_crops_and_reads_the_choice() -> None:
    generator = FakeGenerator(lambda text, schema: json.dumps({"choice": "2"}))
    choice = VLMReranker(generator).choose("the chair near the window", [jpeg(), jpeg()])
    assert choice == 1
    ((content, schema, _),) = generator.calls
    assert [part["type"] for part in content] == ["text", "image", "text", "image", "text"]
    assert content[0]["text"] == "Object 1:"
    assert content[-1]["text"].endswith(json.dumps("the chair near the window"))
    assert schema == choice_schema(2)


def test_one_crop_needs_no_choice() -> None:
    generator = FakeGenerator('{"choice":"1"}')
    assert VLMReranker(generator).choose("chair", [jpeg()]) is None
    assert generator.calls == []
