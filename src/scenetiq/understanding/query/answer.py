from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from loguru import logger

from scenetiq.domain.query import ParsedQuery, QueryObject, QueryParseError, Viewer
from scenetiq.domain.scene import Aspect, FloatArray, Instance
from scenetiq.understanding.query.labels import LabelMatcher, gate_instances
from scenetiq.understanding.query.ranking import Match, run_query
from scenetiq.understanding.query.spatial import run_spatial_query

_QUERY_SCORE_RATIO = 0.5


class TextEncoder(Protocol):
    def encode(self, text: str) -> FloatArray: ...


class QueryEncoder(Protocol):
    def encode_query(self, text: str) -> FloatArray: ...


class QueryParser(Protocol):
    def parse(self, text: str) -> ParsedQuery: ...


@dataclass(frozen=True)
class Answer:
    matches: list[Match]
    relations_applied: bool
    relations_stated: bool
    unsupported: tuple[str, ...]
    parse_failed: bool


def answer_query(
    text: str,
    instances: list[Instance],
    text_encoder: TextEncoder,
    caption_encoder: QueryEncoder,
    parser: QueryParser,
    label_matcher: LabelMatcher | None = None,
    viewer: Viewer | None = None,
) -> Answer:
    gates: dict[tuple[str, ...], dict[int, float]] = {}
    rankings: dict[tuple[str, tuple[Aspect, ...], tuple[str, ...], bool], list[Match]] = {}

    def rank(phrase: str, wanted: QueryObject, cut: bool) -> list[Match]:
        key = (phrase, wanted.aspects, wanted.categories, cut)
        if key not in rankings:
            if wanted.categories not in gates:
                gates[wanted.categories] = gate_instances(
                    wanted.categories, instances, label_matcher
                )
            allowed = gates[wanted.categories]
            rankings[key] = (
                run_query(
                    instances,
                    text_encoder.encode(phrase),
                    caption_encoder.encode_query(phrase),
                    _QUERY_SCORE_RATIO if cut and not wanted.categories else None,
                    wanted.aspects,
                    allowed,
                )
                if allowed
                else []
            )
        return rankings[key]

    parsed: ParsedQuery | None = None
    try:
        parsed = parser.parse(text)
    except QueryParseError as exc:
        logger.warning("Query parser failed; ranking without Relations: {}", exc)
    unsupported = () if parsed is None else parsed.unsupported
    relations_stated = parsed is not None and bool(parsed.constraints)
    if parsed is not None and viewer is None:
        parsed, unsupported = _without_viewer_relations(parsed, unsupported)
    matches = None
    if parsed is not None and parsed.constraints:
        matches = run_spatial_query(
            instances,
            parsed,
            {o.object_id: rank(o.phrase, o, False) for o in parsed.objects},
            viewer,
        )
    relations_applied = matches is not None
    if matches is None:
        phrase, wanted = _plain_object(text, parsed, relations_stated)
        matches = rank(phrase, wanted, True)
    return Answer(
        matches=matches,
        relations_applied=relations_applied,
        relations_stated=relations_stated,
        unsupported=unsupported,
        parse_failed=parsed is None,
    )


def _without_viewer_relations(
    parsed: ParsedQuery, unsupported: Sequence[str]
) -> tuple[ParsedQuery, tuple[str, ...]]:
    dropped = [c for c in parsed.constraints if c.relation.needs_viewer]
    if not dropped:
        return parsed, tuple(unsupported)
    notes = list(unsupported)
    for c in dropped:
        note = f"{c.relation.value.replace('_', ' ')} (no viewer camera)"
        if note not in notes:
            notes.append(note)
    kept = tuple(c for c in parsed.constraints if not c.relation.needs_viewer)
    return dataclasses.replace(parsed, constraints=kept), tuple(notes)


def _plain_object(
    text: str, parsed: ParsedQuery | None, relations_stated: bool
) -> tuple[str, QueryObject]:
    if parsed is None:
        return text, QueryObject("a", text)
    target = next(o for o in parsed.objects if o.object_id == parsed.target)
    if len(parsed.objects) > 1 and not relations_stated:
        return text, target
    return target.phrase, target
