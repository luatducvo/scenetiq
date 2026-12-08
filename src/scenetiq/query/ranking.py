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


def run_query(
    instances: list[Instance],
    image_query: FloatArray,
    caption_query: FloatArray,
    top_k: int | None,
    score_ratio: float | None,
    aspects: Sequence[Aspect] = (),
    allowed: Mapping[int, float] | None = None,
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
    factors = dict.fromkeys(ids, 1.0) if allowed is None else allowed
    candidates = [i for i in ids if i in factors]
    if not candidates:
        return []
    floor = min(fused.values())
    best = max(fused[i] for i in candidates)
    span = best - floor
    score = {
        i: (1.0 if span <= 1e-12 else (fused[i] - floor) / span) * factors[i] for i in candidates
    }
    order = sorted(candidates, key=lambda i: (-score[i], -image[i], i))
    top = score[order[0]]
    matches = []
    for i in order:
        if (top_k is not None and len(matches) == top_k) or (
            score_ratio is not None and score[i] < score_ratio * top
        ):
            break
        matches.append(Match(i, score[i], image[i], *caption[i]))
    return matches
