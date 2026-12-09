from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from scenetiq.domain.scene import Aspect, FloatArray


class Relation(StrEnum):
    ABOVE = "above"
    BELOW = "below"
    ON = "on"
    UNDER = "under"
    NEAR = "near"
    FAR_FROM = "far_from"
    BETWEEN = "between"
    NEAREST_TO = "nearest_to"
    FARTHEST_FROM = "farthest_from"
    LARGEST = "largest"
    SMALLEST = "smallest"
    TALLEST = "tallest"
    LOWEST = "lowest"
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    IN_FRONT_OF = "in_front_of"
    BEHIND = "behind"
    INSIDE = "inside"
    LEFTMOST = "leftmost"
    RIGHTMOST = "rightmost"
    MIDDLE = "middle"

    @property
    def needs_viewer(self) -> bool:
        return self in (
            Relation.LEFT_OF,
            Relation.RIGHT_OF,
            Relation.IN_FRONT_OF,
            Relation.BEHIND,
            Relation.LEFTMOST,
            Relation.RIGHTMOST,
            Relation.MIDDLE,
        )

    @property
    def anchor_count(self) -> int:
        if self in _GROUP_RELATIONS:
            return 0
        return 2 if self is Relation.BETWEEN else 1

    @property
    def takes_ordinal(self) -> bool:
        return self in _ORDINAL_RELATIONS


_GROUP_RELATIONS = frozenset(
    {
        Relation.LARGEST,
        Relation.SMALLEST,
        Relation.TALLEST,
        Relation.LOWEST,
        Relation.LEFTMOST,
        Relation.RIGHTMOST,
        Relation.MIDDLE,
    }
)

_ORDINAL_RELATIONS = frozenset(
    {
        Relation.LARGEST,
        Relation.SMALLEST,
        Relation.TALLEST,
        Relation.LOWEST,
        Relation.LEFTMOST,
        Relation.RIGHTMOST,
        Relation.NEAREST_TO,
        Relation.FARTHEST_FROM,
    }
)


MAX_QUERY_OBJECTS = 4
MAX_CONSTRAINTS = 4
MAX_CATEGORIES = 3
MAX_ORDINAL = 9


@dataclass(frozen=True)
class Viewer:
    position: tuple[float, float, float]
    forward: tuple[float, float, float]


def camera_viewer(cam_to_world: FloatArray) -> Viewer:
    pose = np.asarray(cam_to_world, dtype=np.float64)
    p, f = pose[:3, 3], pose[:3, 2]
    return Viewer((float(p[0]), float(p[1]), float(p[2])), (float(f[0]), float(f[1]), float(f[2])))


@dataclass(frozen=True)
class QueryObject:
    object_id: str
    phrase: str
    aspects: tuple[Aspect, ...] = ()
    categories: tuple[str, ...] = ()


@dataclass(frozen=True)
class Constraint:
    relation: Relation
    subject: str
    anchors: tuple[str, ...] = ()
    ordinal: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.ordinal <= MAX_ORDINAL:
            raise ValueError(f"an ordinal runs from 1 to {MAX_ORDINAL}, got {self.ordinal}")
        if self.ordinal > 1 and not self.relation.takes_ordinal:
            raise ValueError(f"{self.relation} takes no ordinal")


@dataclass(frozen=True)
class ParsedQuery:
    objects: tuple[QueryObject, ...]
    target: str
    constraints: tuple[Constraint, ...] = ()
    unsupported: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.objects:
            raise ValueError("a parsed Query needs at least one object")
        if len(self.objects) > MAX_QUERY_OBJECTS:
            raise ValueError(f"a parsed Query has at most {MAX_QUERY_OBJECTS} objects")
        if len(self.constraints) > MAX_CONSTRAINTS:
            raise ValueError(f"a parsed Query has at most {MAX_CONSTRAINTS} constraints")
        ids = [o.object_id for o in self.objects]
        if len(set(ids)) != len(ids):
            raise ValueError(f"a parsed Query repeats an object id: {ids}")
        if self.target not in ids:
            raise ValueError(f"the target {self.target!r} is not one of the objects {ids}")
        for c in self.constraints:
            for named in (c.subject, *c.anchors):
                if named not in ids:
                    raise ValueError(f"{c.relation} names object {named!r}, which is not listed")
            if len(c.anchors) != c.relation.anchor_count:
                raise ValueError(
                    f"{c.relation} takes {c.relation.anchor_count} Anchor(s), got {len(c.anchors)}"
                )
            if c.subject in c.anchors:
                raise ValueError(f"{c.relation} uses object {c.subject!r} as its own Anchor")
            if len(set(c.anchors)) != len(c.anchors):
                raise ValueError(f"{c.relation} names one Anchor twice: {list(c.anchors)}")


class QueryParseError(Exception): ...
