from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.evaluation.eval_query import ViewerPose
from scenetiq.evaluation.query_vocabulary import CONTAINERS

CONTACT_GAP = 0.15
ABOVE_SLACK = 0.05
ABOVE_SHARE = 0.3
SUPPORT_SHARE = 0.5
UNDER_CLEARANCE = 0.1
NEXT_TO_GAP = 0.3
NEAR_GAP = 1.0
FAR_GAP = 2.5
INSIDE_SHARE = 0.8
VIEW_MARGIN = 0.2
BETWEEN_RANGE = (0.15, 0.85)
BETWEEN_DISTANCE = 0.5
BETWEEN_MIN_SPAN = 0.5
LONG_ASPECT = 2.5
FLAT_RATIO = 0.2


@dataclass(frozen=True)
class TruthObject:
    object_id: int
    name: str
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    color: str = ""

    @property
    def low(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.bbox_min, dtype=np.float64)

    @property
    def high(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.bbox_max, dtype=np.float64)

    @property
    def centre(self) -> npt.NDArray[np.float64]:
        return (self.low + self.high) / 2

    @property
    def volume(self) -> float:
        return float(np.prod(np.maximum(self.high - self.low, 0.0)))

    @property
    def height(self) -> float:
        return float(self.high[2] - self.low[2])

    @property
    def shape(self) -> str:
        sides = np.maximum(self.high[:2] - self.low[:2], 1e-6)
        if self.height <= FLAT_RATIO * float(sides.max()):
            return "flat"
        if float(sides.max() / sides.min()) >= LONG_ASPECT:
            return "long"
        return ""


@dataclass(frozen=True)
class TruthView:
    world_to_camera: npt.NDArray[np.float64]

    def project(self, point: npt.ArrayLike) -> npt.NDArray[np.float64]:
        p = np.append(np.asarray(point, dtype=np.float64), 1.0)
        return (self.world_to_camera @ p)[:3]

    def pose(self) -> ViewerPose:
        cam_to_world = np.linalg.inv(self.world_to_camera)
        position = cam_to_world[:3, 3]
        forward = cam_to_world[:3, 2]
        return (
            (float(position[0]), float(position[1]), float(position[2])),
            (float(forward[0]), float(forward[1]), float(forward[2])),
        )


def _footprint_overlap(a: TruthObject, b: TruthObject) -> float:
    low = np.maximum(a.low[:2], b.low[:2])
    high = np.minimum(a.high[:2], b.high[:2])
    return float(np.prod(np.maximum(high - low, 0.0)))


def footprint_share(subject: TruthObject, anchor: TruthObject) -> float:
    own = float(np.prod(np.maximum(subject.high[:2] - subject.low[:2], 0.0)))
    if own <= 0.0:
        inside = np.all(subject.low[:2] >= anchor.low[:2]) and np.all(
            subject.high[:2] <= anchor.high[:2]
        )
        return 1.0 if inside else 0.0
    return _footprint_overlap(subject, anchor) / own


def box_gap(a: TruthObject, b: TruthObject) -> float:
    per_axis = np.maximum(0.0, np.maximum(a.low - b.high, b.low - a.high))
    return float(np.linalg.norm(per_axis))


def is_above(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    smaller = min(
        float(np.prod(np.maximum(o.high[:2] - o.low[:2], 1e-6))) for o in (subject, anchor)
    )
    return (
        subject.low[2] >= anchor.high[2] - ABOVE_SLACK
        and _footprint_overlap(subject, anchor) / smaller >= ABOVE_SHARE
    )


def is_below(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    return is_above(anchor, subject)


def is_on(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    return (
        abs(subject.low[2] - anchor.high[2]) <= CONTACT_GAP
        and subject.high[2] > anchor.high[2]
        and footprint_share(subject, anchor) >= SUPPORT_SHARE
    )


def is_under(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    return (
        subject.high[2] <= anchor.high[2] - UNDER_CLEARANCE
        and subject.low[2] < anchor.high[2]
        and footprint_share(subject, anchor) >= SUPPORT_SHARE
    )


def is_next_to(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    vertical = min(subject.high[2], anchor.high[2]) - max(subject.low[2], anchor.low[2])
    return box_gap(subject, anchor) <= NEXT_TO_GAP and vertical > 0.0


def is_near(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    return box_gap(subject, anchor) <= NEAR_GAP


def is_far_from(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    return box_gap(subject, anchor) >= FAR_GAP


def is_inside(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    if anchor.name not in CONTAINERS or subject.volume <= 0.0:
        return False
    low = np.maximum(subject.low, anchor.low)
    high = np.minimum(subject.high, anchor.high)
    shared = float(np.prod(np.maximum(high - low, 0.0)))
    return shared / subject.volume >= INSIDE_SHARE


def _offset(subject: TruthObject, anchor: TruthObject, view: TruthView) -> tuple[float, float]:
    s, a = view.project(subject.centre), view.project(anchor.centre)
    return float(s[0] - a[0]), float(s[2] - a[2])


def is_left(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return lateral < -VIEW_MARGIN and abs(lateral) > abs(depth)


def is_right(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return lateral > VIEW_MARGIN and abs(lateral) > abs(depth)


def is_in_front_of(
    subject: TruthObject, anchor: TruthObject, view: TruthView | None = None
) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return depth < -VIEW_MARGIN and abs(depth) > abs(lateral)


def is_behind(subject: TruthObject, anchor: TruthObject, view: TruthView | None = None) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return depth > VIEW_MARGIN and abs(depth) > abs(lateral)


def is_between(subject: TruthObject, first: TruthObject, second: TruthObject) -> bool:
    start, end = first.centre[:2], second.centre[:2]
    segment = end - start
    span = float(np.linalg.norm(segment))
    if span < BETWEEN_MIN_SPAN:
        return False
    point = subject.centre[:2]
    t = float(np.dot(point - start, segment) / span**2)
    distance = float(np.linalg.norm(point - (start + t * segment)))
    return BETWEEN_RANGE[0] <= t <= BETWEEN_RANGE[1] and distance <= BETWEEN_DISTANCE


RelationTest = Callable[[TruthObject, TruthObject, TruthView | None], bool]

PAIR_RELATIONS: dict[str, tuple[RelationTest, str]] = {
    "above": (is_above, "above"),
    "below": (is_below, "below"),
    "on": (is_on, "on"),
    "under": (is_under, "under"),
    "left": (is_left, "to the left of"),
    "right": (is_right, "to the right of"),
    "next_to": (is_next_to, "next to"),
    "near": (is_near, "near"),
    "far_from": (is_far_from, "far from"),
    "in_front_of": (is_in_front_of, "in front of"),
    "behind": (is_behind, "behind"),
    "inside": (is_inside, "inside"),
    "on_top_of": (is_on, "on top of"),
}

VIEWER_RELATIONS = frozenset({"left", "right", "in_front_of", "behind"})


def reference_view(anchor: TruthObject, cameras: Sequence[npt.ArrayLike]) -> TruthView | None:
    best: tuple[float, TruthView] | None = None
    for c2w in cameras:
        world_to_camera = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
        view = TruthView(world_to_camera)
        x, y, z = view.project(anchor.centre)
        if z <= 0.3 or abs(x / z) > 0.6 or abs(y / z) > 0.5:
            continue
        angle = float(np.hypot(x / z, y / z))
        if best is None or angle < best[0]:
            best = (angle, view)
    return None if best is None else best[1]
