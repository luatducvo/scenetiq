from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from scenetiq.domain.query import Constraint, ParsedQuery, Relation, Viewer
from scenetiq.domain.scene import Instance
from scenetiq.grounding.query.ranking import Anchor, Match

_CANDIDATES_PER_OBJECT = 5
_FALLOFF = 0.1
_CAPTION_MARGIN = 0.1
_IMAGE_MARGIN = 0.05
_RELATION_SCORE_RATIO = 0.5
_TARGET_PHRASE_RATIO = 0.5
TARGET_PHRASE_EXPONENT = 1.0
ANCHOR_PHRASE_EXPONENT = 0.5


class UnsupportedRelationError(NotImplementedError): ...


def scene_extent(instances: Sequence[Instance]) -> float:
    if not instances:
        return 0.0
    low = np.min([inst.bbox_min for inst in instances], axis=0)
    high = np.max([inst.bbox_max for inst in instances], axis=0)
    return float(np.linalg.norm(high - low))


def box_gap(a: Instance, b: Instance) -> float:
    per_axis = np.maximum(0.0, np.maximum(a.bbox_min - b.bbox_max, b.bbox_min - a.bbox_max))
    return float(np.linalg.norm(per_axis))


def falloff_score(distance: float, scale: float, falloff: float) -> float:
    if distance <= 0.0:
        return 1.0
    return math.exp(-distance / (falloff * scale))


def near(subject: Instance, anchor: Instance, extent: float, falloff: float) -> float:
    return falloff_score(box_gap(subject, anchor), extent, falloff)


def far_from(subject: Instance, anchor: Instance, extent: float, falloff: float) -> float:
    return 1.0 - near(subject, anchor, extent, falloff)


_UP = 1

_FOOTPRINT = [0, 2]


def _footprint_gap(a: Instance, b: Instance) -> float:
    lo_a, hi_a = a.bbox_min[_FOOTPRINT], a.bbox_max[_FOOTPRINT]
    lo_b, hi_b = b.bbox_min[_FOOTPRINT], b.bbox_max[_FOOTPRINT]
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))))


def _footprint_share(a: Instance, b: Instance) -> float:
    lo_a, hi_a = a.bbox_min[_FOOTPRINT], a.bbox_max[_FOOTPRINT]
    lo_b, hi_b = b.bbox_min[_FOOTPRINT], b.bbox_max[_FOOTPRINT]
    smaller = min(float(np.prod(hi_a - lo_a)), float(np.prod(hi_b - lo_b)))
    if smaller <= 0.0:
        return 1.0 if _footprint_gap(a, b) == 0.0 else 0.0
    shared = np.maximum(0.0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b))
    return min(1.0, float(np.prod(shared)) / smaller)


def above(subject: Instance, anchor: Instance, extent: float, falloff: float) -> float:
    if subject.centroid[_UP] >= anchor.centroid[_UP]:
        return 0.0
    return falloff_score(_footprint_gap(subject, anchor), extent, falloff)


def below(subject: Instance, anchor: Instance, extent: float, falloff: float) -> float:
    return above(anchor, subject, extent, falloff)


def on(subject: Instance, anchor: Instance, extent: float, falloff: float) -> float:
    gap = abs(float(subject.bbox_max[_UP]) - float(anchor.bbox_min[_UP]))
    return (
        above(subject, anchor, extent, falloff)
        * _footprint_share(subject, anchor)
        * falloff_score(gap, extent, falloff)
    )


def under(subject: Instance, anchor: Instance, extent: float, falloff: float) -> float:
    return on(anchor, subject, extent, falloff)


def between(subject: Instance, first: Instance, second: Instance, falloff: float) -> float:
    start = np.asarray(first.centroid, dtype=np.float64)
    segment = np.asarray(second.centroid, dtype=np.float64) - start
    length = float(np.linalg.norm(segment))
    if length <= 0.0:
        return 0.0
    point = np.asarray(subject.centroid, dtype=np.float64)
    t = min(1.0, max(0.0, float(np.dot(point - start, segment)) / length**2))
    distance = float(np.linalg.norm(point - (start + t * segment)))
    return falloff_score(distance, length, falloff)


def ordering_score(
    subject: Instance,
    candidates: Sequence[Instance],
    measure: Callable[[Instance], Any],
    *,
    highest_first: bool,
    position: int = 1,
) -> float:
    value = measure(subject)
    values = sorted({measure(c) for c in candidates} | {value}, reverse=highest_first)
    if len(values) == 1:
        return 1.0
    wanted = min(position, len(values)) - 1
    return 1.0 - abs(values.index(value) - wanted) / (len(values) - 1)


def middle_score(
    subject: Instance, candidates: Sequence[Instance], measure: Callable[[Instance], Any]
) -> float:
    value = measure(subject)
    values = sorted({measure(c) for c in candidates} | {value})
    if len(values) == 1:
        return 1.0
    centre = (len(values) - 1) / 2
    return 1.0 - abs(values.index(value) - centre) / centre


def box_volume(instance: Instance) -> float:
    return float(np.prod(instance.bbox_max - instance.bbox_min))


def instance_size(instance: Instance) -> tuple[float, int]:
    return box_volume(instance), instance.point_count


def centre_distance(a: Instance, b: Instance) -> float:
    return float(np.linalg.norm(np.asarray(a.centroid, np.float64) - b.centroid))


def inside(subject: Instance, anchor: Instance) -> float:
    volume = box_volume(subject)
    if volume <= 0.0:
        low_ok = np.all(subject.bbox_min >= anchor.bbox_min)
        return 1.0 if low_ok and np.all(subject.bbox_max <= anchor.bbox_max) else 0.0
    low = np.maximum(subject.bbox_min, anchor.bbox_min)
    high = np.minimum(subject.bbox_max, anchor.bbox_max)
    shared = np.maximum(0.0, high - low)
    return min(1.0, float(np.prod(shared)) / volume)


_UP_VECTOR = np.array([0.0, -1.0, 0.0])


def viewer_axes(viewer: Viewer) -> tuple[np.ndarray, np.ndarray] | None:
    forward = np.asarray(viewer.forward, dtype=np.float64)
    level = forward - float(forward @ _UP_VECTOR) * _UP_VECTOR
    length = float(np.linalg.norm(level))
    if length < 1e-9:
        return None
    level /= length
    return np.cross(level, _UP_VECTOR), level


def _viewer_offset(
    subject: Instance, anchor: Instance, viewer: Viewer
) -> tuple[float, float] | None:
    axes = viewer_axes(viewer)
    if axes is None:
        return None
    right, ahead = axes
    delta = np.asarray(subject.centroid, np.float64) - np.asarray(anchor.centroid, np.float64)
    return float(delta @ right), float(delta @ ahead)


def _directional(
    subject: Instance,
    anchor: Instance,
    viewer: Viewer | None,
    extent: float,
    falloff: float,
    lateral_sign: int,
    depth_sign: int,
) -> float:
    if viewer is None:
        return 0.0
    offset = _viewer_offset(subject, anchor, viewer)
    if offset is None:
        return 0.0
    lateral, depth = offset
    total = abs(lateral) + abs(depth)
    if total <= 0.0:
        return 0.0
    if lateral_sign:
        if lateral * lateral_sign <= 0.0:
            return 0.0
        share = abs(lateral) / total
    else:
        if depth * depth_sign <= 0.0:
            return 0.0
        share = abs(depth) / total
    return share * falloff_score(box_gap(subject, anchor), extent, falloff)


def left_of(
    subject: Instance, anchor: Instance, viewer: Viewer | None, extent: float, falloff: float
) -> float:
    return _directional(subject, anchor, viewer, extent, falloff, -1, 0)


def right_of(
    subject: Instance, anchor: Instance, viewer: Viewer | None, extent: float, falloff: float
) -> float:
    return _directional(subject, anchor, viewer, extent, falloff, 1, 0)


def in_front_of(
    subject: Instance, anchor: Instance, viewer: Viewer | None, extent: float, falloff: float
) -> float:
    return _directional(subject, anchor, viewer, extent, falloff, 0, -1)


def behind(
    subject: Instance, anchor: Instance, viewer: Viewer | None, extent: float, falloff: float
) -> float:
    return _directional(subject, anchor, viewer, extent, falloff, 0, 1)


def _lateral(viewer: Viewer | None) -> Callable[[Instance], float] | None:
    axes = None if viewer is None else viewer_axes(viewer)
    if axes is None:
        return None
    right = axes[0]
    return lambda c: float(np.asarray(c.centroid, np.float64) @ right)


def leftmost(
    subject: Instance, candidates: Sequence[Instance], viewer: Viewer | None, position: int = 1
) -> float:
    measure = _lateral(viewer)
    if measure is None:
        return 0.0
    return ordering_score(subject, candidates, measure, highest_first=False, position=position)


def rightmost(
    subject: Instance, candidates: Sequence[Instance], viewer: Viewer | None, position: int = 1
) -> float:
    measure = _lateral(viewer)
    if measure is None:
        return 0.0
    return ordering_score(subject, candidates, measure, highest_first=True, position=position)


def middle(subject: Instance, candidates: Sequence[Instance], viewer: Viewer | None) -> float:
    measure = _lateral(viewer)
    if measure is None:
        return 0.0
    return middle_score(subject, candidates, measure)


_MIN_VIEW_COSINE = 0.0


def default_viewer(point: np.ndarray, viewers: Sequence[Viewer]) -> Viewer | None:
    target = np.asarray(point, dtype=np.float64)
    best, best_cosine = None, _MIN_VIEW_COSINE
    for viewer in viewers:
        towards = target - np.asarray(viewer.position, dtype=np.float64)
        forward = np.asarray(viewer.forward, dtype=np.float64)
        length = float(np.linalg.norm(towards)) * float(np.linalg.norm(forward))
        if length < 1e-9:
            continue
        cosine = float(towards @ forward) / length
        if cosine > best_cosine:
            best, best_cosine = viewer, cosine
    return best


def vertical_extent(instance: Instance) -> float:
    return float(instance.bbox_max[_UP] - instance.bbox_min[_UP])


def bottom_height(instance: Instance) -> float:
    return -float(instance.bbox_max[_UP])


def _distance_to(anchor: Instance) -> Callable[[Instance], tuple[float, float]]:
    return lambda c: (box_gap(c, anchor), centre_distance(c, anchor))


def nearest_to(
    subject: Instance, anchor: Instance, candidates: Sequence[Instance], position: int = 1
) -> float:
    return ordering_score(
        subject, candidates, _distance_to(anchor), highest_first=False, position=position
    )


def farthest_from(
    subject: Instance, anchor: Instance, candidates: Sequence[Instance], position: int = 1
) -> float:
    return ordering_score(
        subject, candidates, _distance_to(anchor), highest_first=True, position=position
    )


def largest(subject: Instance, candidates: Sequence[Instance], position: int = 1) -> float:
    return ordering_score(subject, candidates, instance_size, highest_first=True, position=position)


def smallest(subject: Instance, candidates: Sequence[Instance], position: int = 1) -> float:
    return ordering_score(
        subject, candidates, instance_size, highest_first=False, position=position
    )


def tallest(subject: Instance, candidates: Sequence[Instance], position: int = 1) -> float:
    return ordering_score(
        subject, candidates, vertical_extent, highest_first=True, position=position
    )


def lowest(subject: Instance, candidates: Sequence[Instance], position: int = 1) -> float:
    return ordering_score(
        subject, candidates, bottom_height, highest_first=False, position=position
    )


@dataclass(frozen=True)
class RelationContext:
    subject: Instance
    anchors: tuple[Instance, ...]
    subject_candidates: Sequence[Instance]
    extent: float
    falloff: float
    viewer: Viewer | None = None
    ordinal: int = 1


RelationScore = Callable[[RelationContext], float]

RELATION_SCORES: dict[Relation, RelationScore] = {
    Relation.NEAR: lambda c: near(c.subject, c.anchors[0], c.extent, c.falloff),
    Relation.FAR_FROM: lambda c: far_from(c.subject, c.anchors[0], c.extent, c.falloff),
    Relation.ABOVE: lambda c: above(c.subject, c.anchors[0], c.extent, c.falloff),
    Relation.BELOW: lambda c: below(c.subject, c.anchors[0], c.extent, c.falloff),
    Relation.ON: lambda c: on(c.subject, c.anchors[0], c.extent, c.falloff),
    Relation.UNDER: lambda c: under(c.subject, c.anchors[0], c.extent, c.falloff),
    Relation.BETWEEN: lambda c: between(c.subject, c.anchors[0], c.anchors[1], c.falloff),
    Relation.NEAREST_TO: lambda c: nearest_to(
        c.subject, c.anchors[0], c.subject_candidates, c.ordinal
    ),
    Relation.FARTHEST_FROM: lambda c: farthest_from(
        c.subject, c.anchors[0], c.subject_candidates, c.ordinal
    ),
    Relation.LARGEST: lambda c: largest(c.subject, c.subject_candidates, c.ordinal),
    Relation.SMALLEST: lambda c: smallest(c.subject, c.subject_candidates, c.ordinal),
    Relation.TALLEST: lambda c: tallest(c.subject, c.subject_candidates, c.ordinal),
    Relation.LOWEST: lambda c: lowest(c.subject, c.subject_candidates, c.ordinal),
    Relation.LEFTMOST: lambda c: leftmost(c.subject, c.subject_candidates, c.viewer, c.ordinal),
    Relation.RIGHTMOST: lambda c: rightmost(c.subject, c.subject_candidates, c.viewer, c.ordinal),
    Relation.MIDDLE: lambda c: middle(c.subject, c.subject_candidates, c.viewer),
    Relation.LEFT_OF: lambda c: left_of(c.subject, c.anchors[0], c.viewer, c.extent, c.falloff),
    Relation.RIGHT_OF: lambda c: right_of(c.subject, c.anchors[0], c.viewer, c.extent, c.falloff),
    Relation.IN_FRONT_OF: lambda c: in_front_of(
        c.subject, c.anchors[0], c.viewer, c.extent, c.falloff
    ),
    Relation.BEHIND: lambda c: behind(c.subject, c.anchors[0], c.viewer, c.extent, c.falloff),
    Relation.INSIDE: lambda c: inside(c.subject, c.anchors[0]),
}


@dataclass(frozen=True)
class Assignment:
    score: float
    instances: Mapping[str, Instance]


def solve(
    candidates: Mapping[str, Sequence[Instance]],
    constraints: Sequence[Constraint],
    target: str,
    extent: float,
    falloff: float,
    weights: Mapping[str, Mapping[int, float]] | None = None,
    viewer: Viewer | None = None,
    viewers: Sequence[Viewer] = (),
) -> list[Assignment]:
    missing = sorted({c.relation.value for c in constraints if c.relation not in RELATION_SCORES})
    if missing:
        raise UnsupportedRelationError(f"Relations without a scoring function: {missing}")
    chosen_viewers: dict[tuple[str, int], Viewer | None] = {}

    def viewer_for(c: Constraint, chosen: Mapping[str, Instance]) -> Viewer | None:
        if viewer is not None or not viewers or not c.relation.needs_viewer:
            return viewer
        if c.anchors:
            anchor = chosen[c.anchors[0]]
            key, point = (c.anchors[0], anchor.instance_id), anchor.centroid
        else:
            key = (c.subject, -1)
            point = np.mean([inst.centroid for inst in candidates[c.subject]], axis=0)
        if key not in chosen_viewers:
            chosen_viewers[key] = default_viewer(point, viewers)
        return chosen_viewers[key]

    ids = list(candidates)
    best: dict[int, Assignment] = {}
    for combo in itertools.product(*(candidates[i] for i in ids)):
        if len({inst.instance_id for inst in combo}) < len(combo):
            continue
        chosen = dict(zip(ids, combo, strict=True))
        score = 1.0
        if weights is not None:
            for object_id, inst in chosen.items():
                score *= weights.get(object_id, {}).get(inst.instance_id, 1.0)
        for c in constraints:
            if score <= 0.0:
                break
            score *= RELATION_SCORES[c.relation](
                RelationContext(
                    subject=chosen[c.subject],
                    anchors=tuple(chosen[a] for a in c.anchors),
                    subject_candidates=candidates[c.subject],
                    extent=extent,
                    falloff=falloff,
                    viewer=viewer_for(c, chosen),
                    ordinal=c.ordinal,
                )
            )
        key = chosen[target].instance_id
        if key not in best or score > best[key].score:
            best[key] = Assignment(score, chosen)
    position = {inst.instance_id: p for p, inst in enumerate(candidates[target])}
    return sorted(best.values(), key=lambda a: (-a.score, position[_id(a, target)], _id(a, target)))


def _id(assignment: Assignment, object_id: str) -> int:
    return assignment.instances[object_id].instance_id


def apply_candidate_margin(
    shortlist: Sequence[Match], caption_margin: float, image_margin: float
) -> list[Match]:
    if not shortlist:
        return []
    image_floor = max(m.image_score for m in shortlist) - image_margin
    caption_floor = max(m.caption_score for m in shortlist) - caption_margin
    return [
        m for m in shortlist if m.image_score >= image_floor or m.caption_score >= caption_floor
    ]


def run_spatial_query(
    instances: Sequence[Instance],
    parsed: ParsedQuery,
    rankings: Mapping[str, Sequence[Match]],
    viewer: Viewer | None = None,
    viewers: Sequence[Viewer] = (),
) -> list[Match] | None:
    by_id = {inst.instance_id: inst for inst in instances}
    target = next(o for o in parsed.objects if o.object_id == parsed.target)
    candidates: dict[str, list[Match]] = {}
    for o in parsed.objects:
        ranked = list(rankings[o.object_id])
        if o.object_id != parsed.target:
            ranked = apply_candidate_margin(
                ranked[:_CANDIDATES_PER_OBJECT], _CAPTION_MARGIN, _IMAGE_MARGIN
            )
            if not ranked:
                return None
        elif not target.categories and ranked:
            ranked = [m for m in ranked if m.score >= _TARGET_PHRASE_RATIO * ranked[0].score]
        if not ranked:
            return []
        candidates[o.object_id] = ranked
    weights = {
        object_id: {
            m.instance_id: max(m.score, 0.0)
            ** (TARGET_PHRASE_EXPONENT if object_id == parsed.target else ANCHOR_PHRASE_EXPONENT)
            for m in ms
        }
        for object_id, ms in candidates.items()
    }
    assignments = solve(
        {i: [by_id[m.instance_id] for m in ms] for i, ms in candidates.items()},
        parsed.constraints,
        parsed.target,
        scene_extent(instances),
        _FALLOFF,
        weights,
        viewer,
        viewers,
    )
    if not assignments or assignments[0].score <= 0.0:
        return None
    floor = _RELATION_SCORE_RATIO * assignments[0].score
    phrase_match = {m.instance_id: m for m in candidates[parsed.target]}
    matches = []
    for a in assignments:
        if a.score < floor:
            break
        m = phrase_match[_id(a, parsed.target)]
        anchors = tuple(
            Anchor(_id(a, o.object_id), o.phrase)
            for o in parsed.objects
            if o.object_id != parsed.target
        )
        matches.append(
            Match(m.instance_id, a.score, m.image_score, m.caption_score, m.caption_aspect, anchors)
        )
    return matches
