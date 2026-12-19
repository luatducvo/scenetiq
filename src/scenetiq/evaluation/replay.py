from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scenetiq.application.grounding.query.ports import (
    CaptionQueryEncoder,
    ImageTextEncoder,
    LabelMatcher,
    QueryParser,
)
from scenetiq.application.grounding.query.query_answerer import QueryModels
from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Viewer
from scenetiq.domain.instance import Aspect
from scenetiq.domain.query import (
    Answer,
    Constraint,
    ParsedQuery,
    QueryObject,
    QueryParseError,
    Relation,
)
from scenetiq.evaluation.alignment import Similarity
from scenetiq.evaluation.eval_query import ViewerPose


class ReplayMissError(LookupError): ...


def scene_viewer(pose: ViewerPose, scene_to_truth: Similarity) -> Viewer:
    back = scene_to_truth.inverse()
    position = back.apply(np.asarray(pose[0], dtype=np.float64))
    forward = back.rotation @ np.asarray(pose[1], dtype=np.float64)
    return Viewer(
        (float(position[0]), float(position[1]), float(position[2])),
        (float(forward[0]), float(forward[1]), float(forward[2])),
    )


def viewer_to_json(viewer: Viewer | None) -> dict | None:
    if viewer is None:
        return None
    return {"position": list(viewer.position), "forward": list(viewer.forward)}


def viewer_from_json(raw: dict | None) -> Viewer | None:
    if raw is None:
        return None
    p, f = raw["position"], raw["forward"]
    return Viewer((float(p[0]), float(p[1]), float(p[2])), (float(f[0]), float(f[1]), float(f[2])))


def parsed_to_json(parsed: ParsedQuery) -> dict:
    return {
        "objects": [
            {
                "id": o.object_id,
                "phrase": o.phrase,
                "aspects": [a.value for a in o.aspects],
                "categories": list(o.categories),
            }
            for o in parsed.objects
        ],
        "target": parsed.target,
        "constraints": [
            {
                "relation": c.relation.value,
                "subject": c.subject,
                "anchors": list(c.anchors),
                "ordinal": c.ordinal,
            }
            for c in parsed.constraints
        ],
        "unsupported": list(parsed.unsupported),
    }


def parsed_from_json(raw: dict) -> ParsedQuery:
    return ParsedQuery(
        objects=tuple(
            QueryObject(
                o["id"],
                o["phrase"],
                tuple(Aspect(a) for a in o["aspects"]),
                tuple(o.get("categories", ())),
            )
            for o in raw["objects"]
        ),
        target=raw["target"],
        constraints=tuple(
            Constraint(
                Relation(c["relation"]),
                c["subject"],
                tuple(c["anchors"]),
                int(c.get("ordinal", 1)),
            )
            for c in raw["constraints"]
        ),
        unsupported=tuple(raw["unsupported"]),
    )


def _label_key(category: str, labels: Sequence[str]) -> str:
    return json.dumps([category, list(labels)], ensure_ascii=False)


@dataclass
class Recording:
    image: dict[str, FloatArray] = field(default_factory=dict)
    caption: dict[str, FloatArray] = field(default_factory=dict)
    parses: dict[str, dict | None] = field(default_factory=dict)
    labels: dict[str, list[str]] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"parses": self.parses, "labels": self.labels}

    def arrays(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, store in (("image", self.image), ("caption", self.caption)):
            texts = list(store)
            out[f"{name}_texts"] = np.asarray(texts, dtype=str)
            out[f"{name}_vectors"] = (
                np.stack([store[t] for t in texts]).astype(np.float32)
                if texts
                else np.zeros((0, 0), dtype=np.float32)
            )
        return out

    @classmethod
    def from_parts(cls, raw: dict, arrays: dict[str, np.ndarray]) -> Recording:
        stores = {
            name: {
                str(t): np.asarray(v, dtype=np.float32)
                for t, v in zip(arrays[f"{name}_texts"], arrays[f"{name}_vectors"], strict=True)
            }
            for name in ("image", "caption")
        }
        return cls(stores["image"], stores["caption"], dict(raw["parses"]), dict(raw["labels"]))

    def recorded(self, models: QueryModels) -> QueryModels:
        if models.label_matcher is None:
            raise ValueError("recording needs a label matcher")
        return QueryModels(
            _RecordingTextEncoder(self, models.text_encoder),
            _RecordingQueryEncoder(self, models.caption_encoder),
            _RecordingParser(self, models.query_parser),
            _RecordingMatcher(self, models.label_matcher),
            models.reranker,
        )

    def played(self) -> QueryModels:
        return QueryModels(
            _PlayedTextEncoder(self),
            _PlayedQueryEncoder(self),
            _PlayedParser(self),
            _PlayedMatcher(self),
        )


def _played(store: dict, key: str, what: str):
    if key not in store:
        raise ReplayMissError(f"no recorded {what} for {key!r}")
    return store[key]


@dataclass
class _RecordingTextEncoder:
    recording: Recording
    inner: ImageTextEncoder

    def encode_text(self, text: str) -> FloatArray:
        vector = self.inner.encode_text(text)
        self.recording.image[text] = np.asarray(vector, dtype=np.float32)
        return vector


@dataclass
class _RecordingQueryEncoder:
    recording: Recording
    inner: CaptionQueryEncoder

    def encode_query(self, text: str) -> FloatArray:
        vector = self.inner.encode_query(text)
        self.recording.caption[text] = np.asarray(vector, dtype=np.float32)
        return vector


@dataclass
class _RecordingParser:
    recording: Recording
    inner: QueryParser

    def parse(self, text: str) -> ParsedQuery:
        try:
            parsed = self.inner.parse(text)
        except QueryParseError:
            self.recording.parses[text] = None
            raise
        self.recording.parses[text] = parsed_to_json(parsed)
        return parsed


@dataclass
class _RecordingMatcher:
    recording: Recording
    inner: LabelMatcher

    def matching_labels(self, category: str, labels: Sequence[str]) -> frozenset[str]:
        chosen = self.inner.matching_labels(category, labels)
        self.recording.labels[_label_key(category, labels)] = sorted(chosen)
        return chosen


@dataclass
class _PlayedTextEncoder:
    recording: Recording

    def encode_text(self, text: str) -> FloatArray:
        return _played(self.recording.image, text, "image text embedding")


@dataclass
class _PlayedQueryEncoder:
    recording: Recording

    def encode_query(self, text: str) -> FloatArray:
        return _played(self.recording.caption, text, "caption query embedding")


@dataclass
class _PlayedParser:
    recording: Recording

    def parse(self, text: str) -> ParsedQuery:
        raw = _played(self.recording.parses, text, "parse")
        if raw is None:
            raise QueryParseError("the recorded parse failed")
        return parsed_from_json(raw)


@dataclass
class _PlayedMatcher:
    recording: Recording

    def matching_labels(self, category: str, labels: Sequence[str]) -> frozenset[str]:
        key = _label_key(category, labels)
        return frozenset(_played(self.recording.labels, key, "label match"))


class NoParser:
    def parse(self, text: str) -> ParsedQuery:
        raise QueryParseError("parser disabled for the ablation")


def answer_json(answer: Answer, seconds: float) -> dict:
    return {
        "matches": [
            {
                "instance_id": m.instance_id,
                "score": m.score,
                "image_score": m.image_score,
                "caption_score": m.caption_score,
                "anchors": [a.instance_id for a in m.anchors],
            }
            for m in answer.matches
        ],
        "relations_applied": answer.relations_applied,
        "relations_stated": answer.relations_stated,
        "unsupported": list(answer.unsupported),
        "parse_failed": answer.parse_failed,
        "reranked": answer.reranked,
        "seconds": seconds,
    }
