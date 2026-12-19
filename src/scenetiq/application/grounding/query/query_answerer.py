from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from loguru import logger

from scenetiq.application.grounding.query.attribute_scoring import (
    attribute_factors,
    phrase_attributes,
)
from scenetiq.application.grounding.query.instance_ranking import rank_instances
from scenetiq.application.grounding.query.label_gate import gate_instances
from scenetiq.application.grounding.query.ports import (
    CaptionQueryEncoder,
    ImageTextEncoder,
    LabelMatcher,
    QueryParser,
    Reranker,
)
from scenetiq.application.grounding.query.relation_solver import rank_by_relations
from scenetiq.application.grounding.query.reranker import RERANK_COUNT, wants_rerank
from scenetiq.domain.camera import Viewer
from scenetiq.domain.instance import Aspect, Instance
from scenetiq.domain.query import Answer, Match, ParsedQuery, QueryObject, QueryParseError

_QUERY_SCORE_RATIO = 0.5


@dataclass(frozen=True)
class QueryModels:
    text_encoder: ImageTextEncoder
    caption_encoder: CaptionQueryEncoder
    query_parser: QueryParser
    label_matcher: LabelMatcher | None = None
    reranker: Reranker | None = None


@dataclass(frozen=True)
class SearchableScene:
    instances: list[Instance]
    capture_viewers: Sequence[Viewer] = ()
    crop: Callable[[int], bytes | None] | None = None


class QueryAnswerer:
    def __init__(self, models: QueryModels) -> None:
        self.models = models

    def answer(self, text: str, scene: SearchableScene, viewer: Viewer | None = None) -> Answer:
        ranker = _PhraseRanker(scene.instances, self.models)
        parsed: ParsedQuery | None = None
        try:
            parsed = self.models.query_parser.parse(text)
        except QueryParseError as exc:
            logger.warning("Query parser failed; ranking without Relations: {}", exc)
        unsupported = () if parsed is None else parsed.unsupported
        relations_stated = parsed is not None and bool(parsed.constraints)
        if parsed is not None and viewer is None and not scene.capture_viewers:
            parsed, unsupported = _without_viewer_relations(parsed, unsupported)
        matches = None
        if parsed is not None and parsed.constraints:
            matches = rank_by_relations(
                scene.instances,
                parsed,
                {o.object_id: ranker.rank(o.phrase, o, False) for o in parsed.objects},
                viewer,
                scene.capture_viewers,
            )
        relations_applied = matches is not None
        if matches is None:
            phrase, wanted = _plain_object(text, parsed, relations_stated)
            matches = ranker.rank(phrase, wanted, True, parsed is not None)
        reranked = False
        reranker, crop = self.models.reranker, scene.crop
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


class _PhraseRanker:
    def __init__(self, instances: list[Instance], models: QueryModels) -> None:
        self._instances = instances
        self._models = models
        self._by_id = {inst.instance_id: inst for inst in instances}
        self._gates: dict[tuple[str, ...], dict[int, float]] = {}
        self._rankings: dict[
            tuple[str, str, tuple[Aspect, ...], tuple[str, ...], bool], list[Match]
        ] = {}

    def rank(self, phrase: str, wanted: QueryObject, cut: bool, parsed: bool = True) -> list[Match]:
        key = (phrase, wanted.phrase if parsed else "", wanted.aspects, wanted.categories, cut)
        if key not in self._rankings:
            allowed = self._allowed(wanted, parsed)
            self._rankings[key] = (
                rank_instances(
                    self._instances,
                    self._models.text_encoder.encode_text(phrase),
                    self._models.caption_encoder.encode_query(phrase),
                    _QUERY_SCORE_RATIO if cut and not wanted.categories else None,
                    wanted.aspects,
                    allowed,
                )
                if allowed
                else []
            )
        return self._rankings[key]

    def _allowed(self, wanted: QueryObject, parsed: bool) -> dict[int, float]:
        if wanted.categories not in self._gates:
            self._gates[wanted.categories] = gate_instances(
                wanted.categories, self._instances, self._models.label_matcher
            )
        allowed = self._gates[wanted.categories]
        if not parsed or not allowed:
            return allowed
        attributes = phrase_attributes(wanted.phrase, wanted.categories)
        extra = attribute_factors(attributes, [self._by_id[i] for i in allowed])
        return {i: f * extra[i] for i, f in allowed.items()} if extra else allowed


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
