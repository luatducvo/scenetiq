import numpy as np
import pytest

from scenetiq.application.grounding.query.query_answerer import QueryModels
from scenetiq.domain.instance import Aspect
from scenetiq.domain.query import Constraint, ParsedQuery, QueryObject, QueryParseError, Relation
from scenetiq.evaluation.alignment import Similarity
from scenetiq.evaluation.replay import (
    Recording,
    ReplayMissError,
    parsed_from_json,
    parsed_to_json,
    scene_viewer,
    viewer_from_json,
    viewer_to_json,
)
from tests.support.factories import vector
from tests.support.fakes import (
    FakeLabelMatcher,
    FakeQueryEncoder,
    FakeQueryParser,
    FakeTextEncoder,
)

PARSED = ParsedQuery(
    (
        QueryObject("a", "black chair", (Aspect.IDENTITY, Aspect.APPEARANCE), ("chair",)),
        QueryObject("b", "table", (Aspect.IDENTITY,), ("table", "desk")),
    ),
    "a",
    (Constraint(Relation.LEFT_OF, "a", ("b",)),),
    ("in the bedroom",),
)


def test_parsed_query_round_trips_through_json() -> None:
    assert parsed_from_json(parsed_to_json(PARSED)) == PARSED


def test_recording_plays_back_what_it_recorded() -> None:
    known = {"chair": vector(1.0, 0.0), "table": vector(0.0, 1.0)}
    recording = Recording()
    models = recording.recorded(
        QueryModels(
            FakeTextEncoder(known),
            FakeQueryEncoder(known),
            FakeQueryParser(PARSED),
            FakeLabelMatcher({"seat": {"stool"}}),
        )
    )
    assert models.label_matcher is not None
    models.text_encoder.encode_text("chair")
    models.caption_encoder.encode_query("table")
    models.query_parser.parse("the black chair left of the table")
    models.label_matcher.matching_labels("seat", ["desk", "stool"])

    stored = Recording.from_parts(recording.to_json(), recording.arrays())
    played = stored.played()
    text, caption = played.text_encoder, played.caption_encoder
    parser, matcher = played.query_parser, played.label_matcher
    assert matcher is not None
    assert text.encode_text("chair") == pytest.approx(known["chair"])
    assert caption.encode_query("table") == pytest.approx(known["table"])
    assert parser.parse("the black chair left of the table") == PARSED
    assert matcher.matching_labels("seat", ["desk", "stool"]) == {"stool"}
    with pytest.raises(ReplayMissError):
        text.encode_text("sofa")
    with pytest.raises(ReplayMissError):
        matcher.matching_labels("seat", ["stool"])


def test_recording_keeps_parse_failures() -> None:
    recording = Recording()
    models = recording.recorded(
        QueryModels(
            FakeTextEncoder({}),
            FakeQueryEncoder({}),
            FakeQueryParser(QueryParseError("cut off")),
            FakeLabelMatcher({}),
        )
    )
    with pytest.raises(QueryParseError):
        models.query_parser.parse("chair")
    played = Recording.from_parts(recording.to_json(), recording.arrays()).played()
    with pytest.raises(QueryParseError):
        played.query_parser.parse("chair")


def test_empty_recording_round_trips() -> None:
    empty = Recording.from_parts(Recording().to_json(), Recording().arrays())
    assert empty.image == {} and empty.caption == {}


def test_scene_viewer_undoes_the_alignment_to_the_truth() -> None:
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    to_truth = Similarity(2.0, turn, np.array([1.0, 0.0, 0.0]))
    position = np.array([0.5, 1.0, -1.0])
    forward = np.array([1.0, 0.0, 0.0])
    viewer = scene_viewer((tuple(to_truth.apply(position)), tuple(turn @ forward)), to_truth)
    assert viewer.position == pytest.approx(tuple(position))
    assert viewer.forward == pytest.approx(tuple(forward))
    assert viewer_from_json(viewer_to_json(viewer)) == viewer
    assert viewer_to_json(None) is None
