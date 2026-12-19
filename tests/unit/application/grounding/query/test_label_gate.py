import json

import pytest

from scenetiq.application.grounding.query.label_gate import (
    CONFIRM_SCHEMA,
    INEXACT_LABEL_FACTOR,
    VLMLabelMatcher,
    confirm_prompt,
    exact_label,
    gate_instances,
    label_fits,
    match_prompt,
    read_confirmation,
    read_matching_labels,
    singular,
)
from scenetiq.domain.instance import Caption
from tests.support.factories import make_instance
from tests.support.fakes import FakeGenerator, FakeLabelMatcher


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("boxes", "box"),
        ("shelves", "shelf"),
        ("pillows", "pillow"),
        ("batteries", "battery"),
        ("glass", "glass"),
        ("bus", "bus"),
        ("mice", "mouse"),
        ("tv", "tv"),
    ],
)
def test_singular(word: str, expected: str) -> None:
    assert singular(word) == expected


@pytest.mark.parametrize(
    ("category", "label", "fits", "exact"),
    [
        ("chair", "office chair", True, False),
        ("chairs", "chair", True, True),
        ("bookshelf", "book shelf", True, True),
        ("cabinet", "kitchen cabinet", True, False),
        ("office chair", "chair", False, False),
        ("toilet", "toilet paper", False, False),
        ("monitor", "monitor light", False, False),
        ("bookshelf", "shelf", False, False),
        ("microwave", "cabinet", False, False),
        ("window", "door", False, False),
        ("", "door", False, False),
    ],
)
def test_label_fits_by_head_noun(category: str, label: str, fits: bool, exact: bool) -> None:
    assert label_fits(category, label) is fits
    assert exact_label(category, label) is exact


def thing(instance_id: int, name: str, *synonyms: str):
    return make_instance(instance_id, caption=Caption(name, synonyms=synonyms))


SCENE = [
    thing(1, "chair"),
    thing(2, "office chair"),
    thing(3, "instant pot", "pressure cooker"),
    thing(4, "wall"),
    thing(5, "toilet paper"),
]


def test_gate_without_categories_drops_structural_instances() -> None:
    assert set(gate_instances((), SCENE, None)) == {1, 2, 3, 5}


def test_gate_keeps_exact_labels_whole_and_narrower_labels_scaled() -> None:
    kept = gate_instances(("chair",), SCENE, None)
    assert kept == {1: 1.0, 2: INEXACT_LABEL_FACTOR}


def test_gate_reads_synonyms() -> None:
    assert gate_instances(("pressure cooker",), SCENE, None) == {3: 1.0}


def test_gate_keeps_asked_structural_instances() -> None:
    assert gate_instances(("wall",), SCENE, None) == {4: 1.0}


def test_gate_is_empty_for_an_absent_kind() -> None:
    assert gate_instances(("toilet",), SCENE, None) == {}


def test_gate_asks_the_matcher_only_when_no_label_fits() -> None:
    matcher = FakeLabelMatcher({"seat": {"chair", "office chair"}})
    kept = gate_instances(("seat",), SCENE, matcher)
    assert kept == {1: INEXACT_LABEL_FACTOR, 2: INEXACT_LABEL_FACTOR}
    assert matcher.calls == [
        ("seat", ("chair", "instant pot", "office chair", "toilet paper", "wall"))
    ]
    gate_instances(("chair",), SCENE, matcher)
    assert len(matcher.calls) == 1


def test_read_matching_labels_keeps_known_names() -> None:
    labels = ["chair", "desk"]
    assert read_matching_labels('{"labels": ["chair", "sofa", 3]}', labels) == {"chair"}
    assert read_matching_labels("cut off {", labels) is None
    assert read_matching_labels('{"labels": "chair"}', labels) is None


def _matcher_replies(picked: list[str], confirmed: set[str]):
    def reply(text: str, schema: dict) -> str:
        if schema is CONFIRM_SCHEMA:
            name = json.loads(text.rsplit("Name: ", 1)[1])
            return json.dumps({"answer": "yes" if name in confirmed else "no"})
        return json.dumps({"labels": picked})

    return reply


def test_vlm_matcher_sends_names_as_an_enum_and_caches() -> None:
    generator = FakeGenerator(_matcher_replies(["stool"], {"stool"}))
    matcher = VLMLabelMatcher(generator)
    assert matcher.matching_labels("chair", ["desk", "stool"]) == {"stool"}
    assert matcher.matching_labels("chair", ["desk", "stool"]) == {"stool"}
    (content, schema, budget), (confirm, confirm_schema, _) = generator.calls
    assert content == [{"type": "text", "text": match_prompt("chair", ("desk", "stool"))}]
    assert schema["properties"]["labels"]["items"]["enum"] == ["desk", "stool"]
    assert budget > len('{"labels":["desk","stool"]}')
    assert confirm == [{"type": "text", "text": confirm_prompt("chair", "stool")}]
    assert confirm_schema is CONFIRM_SCHEMA


def test_vlm_matcher_keeps_only_confirmed_names() -> None:
    generator = FakeGenerator(_matcher_replies(["office chair", "couch"], {"couch"}))
    matcher = VLMLabelMatcher(generator)
    assert matcher.matching_labels("sofa", ["couch", "desk", "office chair"]) == {"couch"}


def test_vlm_matcher_asks_nothing_more_when_no_name_is_picked() -> None:
    generator = FakeGenerator(_matcher_replies([], set()))
    matcher = VLMLabelMatcher(generator)
    assert matcher.matching_labels("bicycle", ["desk"]) == frozenset()
    assert len(generator.calls) == 1


def test_read_confirmation_needs_a_yes() -> None:
    assert read_confirmation('{"answer": "yes"}')
    assert not read_confirmation('{"answer": "no"}')
    assert not read_confirmation("yes")
    assert not read_confirmation('{"answer": "yes"')


def test_vlm_matcher_without_names_or_with_an_unusable_reply() -> None:
    generator = FakeGenerator("no json")
    matcher = VLMLabelMatcher(generator)
    assert matcher.matching_labels("chair", []) == frozenset()
    assert generator.calls == []
    assert matcher.matching_labels("chair", ["stool"]) == frozenset()


def test_match_prompt_quotes_the_kind_and_names_as_json() -> None:
    prompt = match_prompt('ghế "x"', ["chair"])
    assert json.dumps('ghế "x"', ensure_ascii=False) in prompt
    assert prompt.endswith(json.dumps(["chair"]))
