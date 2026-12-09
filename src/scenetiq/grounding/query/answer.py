from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from loguru import logger

from scenetiq.domain.query import ParsedQuery, QueryObject, QueryParseError, Viewer
from scenetiq.domain.scene import Aspect, FloatArray, Instance
from scenetiq.grounding.query.attributes import attribute_factors, phrase_attributes
from scenetiq.grounding.query.labels import LabelMatcher, gate_instances
from scenetiq.grounding.query.ranking import Match, run_query
from scenetiq.grounding.query.rerank import RERANK_COUNT, Reranker, wants_rerank
from scenetiq.grounding.query.spatial import run_spatial_query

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
    reranked: bool = False


def answer_query(
    text: str,
    instances: list[Instance],
    text_encoder: TextEncoder,
    caption_encoder: QueryEncoder,
    parser: QueryParser,
    label_matcher: LabelMatcher | None = None,
    viewer: Viewer | None = None,
    viewers: Sequence[Viewer] = (),
    reranker: Reranker | None = None,
    crop: Callable[[int], bytes | None] | None = None,
) -> Answer:
    gates: dict[tuple[str, ...], dict[int, float]] = {}
    rankings: dict[tuple[str, str, tuple[Aspect, ...], tuple[str, ...], bool], list[Match]] = {}
    by_id = {inst.instance_id: inst for inst in instances}

    def rank(phrase: str, wanted: QueryObject, cut: bool, parsed: bool = True) -> list[Match]:
        key = (phrase, wanted.phrase if parsed else "", wanted.aspects, wanted.categories, cut)
        if key not in rankings:
            if wanted.categories not in gates:
                gates[wanted.categories] = gate_instances(
                    wanted.categories, instances, label_matcher
                )
            allowed = gates[wanted.categories]
            if parsed and allowed:
                attributes = phrase_attributes(wanted.phrase, wanted.categories)
                extra = attribute_factors(attributes, [by_id[i] for i in allowed])
                if extra:
                    allowed = {i: f * extra[i] for i, f in allowed.items()}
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
    if parsed is not None and viewer is None and not viewers:
        parsed, unsupported = _without_viewer_relations(parsed, unsupported)
    matches = None
    if parsed is not None and parsed.constraints:
        matches = run_spatial_query(
            instances,
            parsed,
            {o.object_id: rank(o.phrase, o, False) for o in parsed.objects},
            viewer,
            viewers,
        )
    relations_applied = matches is not None
    if matches is None:
        phrase, wanted = _plain_object(text, parsed, relations_stated)
        matches = rank(phrase, wanted, True, parsed is not None)
    reranked = False
    if reranker is not None and crop is not None and len(matches) > 1 and wants_rerank(parsed):
        matches, reranked = _rerank(text, matches, reranker, crop)
    return Answer(
        matches=matches,
        relations_applied=relations_applied,
        relations_stated=relations_stated,
        unsupported=unsupported,
        parse_failed=parsed is None,
        reranked=reranked,
    )


def _rerank(
    text: str, matches: list[Match], reranker: Reranker, crop: Callable[[int], bytes | None]
) -> tuple[list[Match], bool]:
    shown = [(m, image) for m in matches[:RERANK_COUNT] if (image := crop(m.instance_id))]
    if len(shown) < 2:
        return matches, False
    choice = reranker.choose(text, [image for _, image in shown])
    if choice is None:
        return matches, False
    chosen = shown[choice][0]
    return [chosen, *(m for m in matches if m is not chosen)], True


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
