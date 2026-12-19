import json
from typing import Any

import numpy as np
import pytest

from scenetiq.application.grounding.captioning import (
    CAPTION_MAX_NEW_TOKENS,
    CAPTION_SCHEMA,
    MAX_DESCRIPTION_LENGTH,
    MAX_NAME_LENGTH,
    MAX_SYNONYMS,
    UnusableReplyError,
    caption_batches,
    embed_descriptions,
    parse_caption,
    read_caption,
)
from scenetiq.application.grounding.ports import GenerationResult, GenerationStats
from scenetiq.domain.instance import Aspect, Caption
from tests.support.fakes import FakeCaptioner, FakeDocumentEncoder


def reply(**fields: Any) -> str:
    raw: dict[str, Any] = {
        "name": "mug",
        "synonyms": ["cup"],
        "identity": "A mug for drinks.",
        "appearance": "Red and round.",
        "material": "",
        "use": "Holds coffee.",
    }
    raw.update(fields)
    return json.dumps(raw)


def test_parse_caption_reads_every_field() -> None:
    caption = parse_caption(f"Sure. {reply()}")
    assert caption == Caption(
        name="mug",
        synonyms=("cup",),
        identity="A mug for drinks.",
        appearance="Red and round.",
        use="Holds coffee.",
    )


def test_parse_caption_cleans_synonyms() -> None:
    many = parse_caption(reply(synonyms=[" a ", "", 3, "b", "c", "d"]))
    assert many.synonyms == ("a", "b", "c")
    assert len(many.synonyms) == MAX_SYNONYMS
    assert parse_caption(reply(synonyms="cup")).synonyms == ("cup",)
    assert parse_caption(reply(synonyms=None)).synonyms == ()


@pytest.mark.parametrize(
    ("name", "synonyms", "identity"),
    [
        ("lamp", [], "A lamp."),
        ("apple", ["fruit"], "An apple, also called a fruit."),
        ("sofa", ["couch", "settee", "divan"], "A sofa, also called a couch, settee or divan."),
    ],
)
def test_parse_caption_writes_a_missing_identity(
    name: str, synonyms: list[str], identity: str
) -> None:
    caption = parse_caption(reply(name=name, synonyms=synonyms, identity=" "))
    assert caption.identity == identity


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no json", "no JSON object"),
        ('{"name": "mug"', "no JSON object"),
        ('{"name": "mug",}', "not valid JSON"),
        (reply(name="  "), "no name"),
        (reply(name=5), "no name"),
    ],
)
def test_parse_caption_refuses_unusable_replies(text: str, message: str) -> None:
    with pytest.raises(UnusableReplyError, match=message):
        parse_caption(text)


def test_caption_schema_requires_every_aspect() -> None:
    assert CAPTION_SCHEMA["required"] == ["name", "synonyms", *(a.value for a in Aspect)]


def test_embed_descriptions_keeps_one_vector_per_description() -> None:
    encoder = FakeDocumentEncoder(dimension=3)
    captions = {
        1: Caption("cup", identity="A cup.", use="Drinking."),
        2: Caption("lamp"),
    }
    embedded = embed_descriptions(captions, encoder)
    assert encoder.calls == [["A cup.", "Drinking."]]
    assert embedded[1].caption is captions[1]
    np.testing.assert_array_equal(embedded[1].embeddings[Aspect.IDENTITY], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(embedded[1].embeddings[Aspect.USE], [0.0, 1.0, 0.0])
    assert embedded[2].embeddings == {}


def test_read_caption_names_the_instance_it_failed_for() -> None:
    assert read_caption(4, reply()).name == "mug"
    with pytest.raises(UnusableReplyError, match="Instance 4 got no Caption: no name"):
        read_caption(4, reply(name=" "))


def test_token_budget_fits_the_longest_reply_the_schema_allows() -> None:
    widest = "\U0001f600"
    longest = json.dumps(
        {
            "name": widest * MAX_NAME_LENGTH,
            "synonyms": [widest * MAX_NAME_LENGTH] * MAX_SYNONYMS,
            **{a.value: widest * MAX_DESCRIPTION_LENGTH for a in Aspect},
        }
    )
    assert len(longest.encode()) <= CAPTION_MAX_NEW_TOKENS


def test_caption_batches_asks_in_batches_and_keeps_the_order() -> None:
    images = {7: ["a"], 3: ["b", "c"], 5: ["d"]}
    captioner = FakeCaptioner(
        {"a": reply(name="mug"), "b": reply(name="lamp"), "d": reply(name="desk")}
    )
    ticks: list[int] = []
    captions, stats = caption_batches(images, captioner, 2, lambda: ticks.append(1))
    assert captioner.calls == [[["a"], ["b", "c"]], [["d"]]]
    assert [(iid, c.name) for iid, c in captions.items()] == [(7, "mug"), (3, "lamp"), (5, "desk")]
    assert len(ticks) == 3
    assert stats.replies == 3
    assert stats.batches == 2
    assert stats.new_tokens == 30


def test_caption_batches_names_the_instance_of_an_unusable_reply() -> None:
    captioner = FakeCaptioner({"a": reply(), "b": "cut off {"})
    with pytest.raises(UnusableReplyError, match="Instance 4"):
        caption_batches({1: ["a"], 4: ["b"]}, captioner, 8, lambda: None)


def test_caption_batches_refuses_a_short_batch() -> None:
    class Short:
        def describe_many(self, image_sets: list[list[Any]]) -> GenerationResult:
            return GenerationResult([], GenerationStats())

    with pytest.raises(UnusableReplyError, match="asked for 1 Captions, got 0"):
        caption_batches({1: ["a"]}, Short(), 8, lambda: None)


def test_generation_stats_add_up_and_summarize() -> None:
    total = GenerationStats(2, 1, 100, 40, 1.0, 5.0) + GenerationStats(1, 1, 50, 20, 0.5, 2.0)
    assert total == GenerationStats(3, 2, 150, 60, 1.5, 7.0)
    assert "60 new tokens" in total.summary()
    assert "10.9 new tokens/s" in total.summary()
    assert "0.0 new tokens/s" in GenerationStats().summary()
