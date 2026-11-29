from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from scenetiq.domain.query import ParsedQuery, QueryObject, QueryParseError
from scenetiq.domain.scene import Instance
from scenetiq.query.ranking import Match, run_query
from scenetiq.query.spatial import run_spatial_query

if TYPE_CHECKING:
    from scenetiq.pipeline.models.qwen3_embedding import Qwen3Embedder
    from scenetiq.pipeline.models.siglip2 import SigLIP2
    from scenetiq.query.parser import VLMQueryParser

QUERY_TOP_K = 5
QUERY_MAX_TOP_K = 20
_QUERY_SCORE_RATIO = 0.5


@dataclass(frozen=True)
class Answer:
    matches: list[Match]
    relations_applied: bool
    relations_stated: bool
    unsupported: tuple[str, ...]
    parse_failed: bool


def answer_query(
    text: str,
    top_k: int,
    instances: list[Instance],
    text_encoder: SigLIP2,
    caption_encoder: Qwen3Embedder,
    parser: VLMQueryParser,
) -> Answer:
    # A Scene where no Instance got a Caption has no Caption ranking: skip encoding.
    captioned = any(inst.caption_embeddings for inst in instances)

    def rank(wanted: QueryObject, top_k: int | None, score_ratio: float | None) -> list[Match]:
        return run_query(
            instances,
            text_encoder.encode(wanted.phrase),
            top_k,
            score_ratio,
            caption_encoder.encode_query(wanted.phrase) if captioned else None,
            wanted.aspects,
            phrase=wanted.phrase,
        )

    # Only a parse failure the parser reports falls back; any other exception is a bug.
    parsed: ParsedQuery | None = None
    with contextlib.suppress(QueryParseError):
        parsed = parser.parse(text)
    matches = None
    if parsed is not None and parsed.constraints:
        matches = run_spatial_query(instances, parsed, lambda o, k: rank(o, k, None), top_k)
    relations_applied = matches is not None
    if matches is None:  # no Relation, no valid assignment or no parse: plain Query
        matches = rank(_plain_object(text, parsed), top_k, _QUERY_SCORE_RATIO)
    return Answer(
        matches=matches,
        relations_applied=relations_applied,
        relations_stated=parsed is not None and bool(parsed.constraints),
        unsupported=() if parsed is None else parsed.unsupported,
        parse_failed=parsed is None,
    )


def _plain_object(text: str, parsed: ParsedQuery | None) -> QueryObject:
    if parsed is None or (len(parsed.objects) > 1 and not parsed.constraints):
        return QueryObject("a", text)
    return next(o for o in parsed.objects if o.object_id == parsed.target)
