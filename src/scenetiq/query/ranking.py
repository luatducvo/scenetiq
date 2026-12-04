import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from scenetiq.domain.scene import Aspect, FloatArray, Instance


class MissingEmbeddingsError(ValueError): ...


@dataclass(frozen=True)
class Anchor:
    instance_id: int
    phrase: str


@dataclass(frozen=True)
class Match:
    instance_id: int
    score: float
    image_score: float
    caption_score: float
    caption_aspect: Aspect
    anchors: tuple[Anchor, ...] = ()


def best_description(
    embeddings: Mapping[Aspect, FloatArray],
    query: FloatArray,
    aspects: Sequence[Aspect] = (),
) -> tuple[float, Aspect]:
    asked = [a for a in Aspect if a in aspects and a in embeddings]
    pool = asked or [a for a in Aspect if a in embeddings]
    if not pool:
        raise ValueError("no Caption embeddings to compare")
    scored = [(float(np.asarray(embeddings[a], np.float32) @ query), a) for a in pool]
    return max(scored, key=lambda pair: pair[0])


def standardize(values: Sequence[float]) -> list[float]:
    if not len(values):
        return []
    array = np.asarray(values, dtype=np.float64)
    deviation = float(array.std())
    if deviation < 1e-12:
        return [0.0] * len(array)
    return ((array - array.mean()) / deviation).tolist()


def _tokenize_label(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    stopwords = {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "and",
        "or",
        "is",
        "it",
        "this",
        "that",
        "thing",
        "object",
        "kind",
        "type",
        "some",
    }
    words = {w for w in tokens if w not in stopwords and len(w) > 1}
    stems = set(words)
    for w in words:
        if w.endswith("es") and len(w) > 3:
            stems.add(w[:-2])
        elif w.endswith("s") and len(w) > 2:
            stems.add(w[:-1])
    return stems


def is_semantic_match(
    phrase: str,
    instance: Instance,
    caption_score: float,
    aspects: Sequence[Aspect] = (),
    min_confidence: float = 0.35,
) -> bool:
    words = _tokenize_label(phrase)
    if not words:
        return True
    caption = instance.caption
    named = _tokenize_label(caption.name).union(*(_tokenize_label(s) for s in caption.synonyms))
    if words & named:
        return True
    for a in aspects or Aspect:
        description = caption.description(a)
        if description and words & _tokenize_label(description):
            return True
    return caption_score >= min_confidence


def run_query(
    instances: list[Instance],
    image_query: FloatArray,
    caption_query: FloatArray,
    top_k: int | None,
    score_ratio: float | None,
    aspects: Sequence[Aspect] = (),
    phrase: str | None = None,
) -> list[Match]:
    if not instances:
        return []
    embeddings = [inst.embedding for inst in instances]
    if any(e is None for e in embeddings):
        raise MissingEmbeddingsError("Scene Instances have no embeddings yet")
    ids = [inst.instance_id for inst in instances]
    matrix = np.stack([e for e in embeddings if e is not None]).astype(np.float32)
    image = dict(zip(ids, (matrix @ np.asarray(image_query, np.float32)).tolist(), strict=True))
    query = np.asarray(caption_query, np.float32)
    caption = {
        inst.instance_id: best_description(inst.caption_embeddings, query, aspects)
        for inst in instances
    }
    image_z = standardize([image[i] for i in ids])
    caption_z = standardize([caption[i][0] for i in ids])
    fused = {i: (a + b) / 2 for i, a, b in zip(ids, image_z, caption_z, strict=True)}

    order = sorted(ids, key=lambda i: (-fused[i], -image[i], i))

    if phrase is not None:
        by_id = {inst.instance_id: inst for inst in instances}
        candidates = [
            i for i in order if is_semantic_match(phrase, by_id[i], caption[i][0], aspects)
        ]
        if not candidates:
            return []
    else:
        candidates = order

    best = max(fused[i] for i in candidates)
    matches = []
    for i in candidates:
        score = fused[i] / best if best > 1e-12 else 1.0
        if (top_k is not None and len(matches) == top_k) or (
            score_ratio is not None and score < score_ratio
        ):
            break
        matches.append(Match(i, score, image[i], *caption[i]))
    return matches
