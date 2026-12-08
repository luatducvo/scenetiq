from __future__ import annotations

import colorsys
import itertools
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt


class QueryGroup(StrEnum):
    SEMANTIC = "semantic"
    ATTRIBUTE = "attribute"
    SPATIAL = "spatial"
    COMPOSITIONAL = "compositional"
    REFERRING = "referring"


GROUP_TITLES: dict[QueryGroup, str] = {
    QueryGroup.SEMANTIC: "A. Semantic / Category-based Grounding",
    QueryGroup.ATTRIBUTE: "B. Attribute-based Grounding",
    QueryGroup.SPATIAL: "C. Spatial Relationship Grounding",
    QueryGroup.COMPOSITIONAL: "D. Compositional Grounding",
    QueryGroup.REFERRING: "E. Referring expressions (ScanRefer, Nr3D)",
}

KINDS: dict[QueryGroup, tuple[str, ...]] = {
    QueryGroup.SEMANTIC: ("name", "long_tail", "synonym", "absent"),
    QueryGroup.ATTRIBUTE: ("color", "size", "shape", "material", "appearance", "color+size"),
    QueryGroup.SPATIAL: (
        "above",
        "below",
        "on",
        "under",
        "left",
        "right",
        "next_to",
        "near",
        "far_from",
        "in_front_of",
        "behind",
        "inside",
        "on_top_of",
        "between",
    ),
    QueryGroup.COMPOSITIONAL: ("attribute+spatial", "spatial+spatial", "attribute_anchor"),
    QueryGroup.REFERRING: ("scanrefer", "nr3d"),
}

SCENE_GROUPS: tuple[QueryGroup, ...] = tuple(g for g in QueryGroup if g is not QueryGroup.REFERRING)

RELATION_FAMILIES: dict[str, str] = {
    "above": "vertical",
    "below": "vertical",
    "on": "vertical",
    "under": "vertical",
    "left": "horizontal",
    "right": "horizontal",
    "next_to": "proximity",
    "near": "proximity",
    "far_from": "proximity",
    "in_front_of": "depth",
    "behind": "depth",
    "inside": "containment",
    "on_top_of": "containment",
    "between": "multi-reference",
}

SYNONYMS: dict[str, tuple[str, ...]] = {
    "trash can": ("garbage bin", "waste basket"),
    "sofa": ("couch",),
    "tv": ("television",),
    "refrigerator": ("fridge",),
    "monitor": ("computer screen",),
    "computer tower": ("desktop computer case",),
    "office chair": ("swivel chair",),
    "bookshelf": ("bookcase",),
    "ceiling lamp": ("ceiling light",),
    "table lamp": ("desk lamp",),
    "backpack": ("rucksack",),
    "plant": ("houseplant",),
    "plant pot": ("flower pot",),
    "cup": ("mug",),
    "tap": ("faucet",),
    "socket": ("power outlet",),
    "light switch": ("wall switch",),
    "telephone": ("phone",),
    "laptop": ("notebook computer",),
    "shoes": ("sneakers",),
    "jacket": ("coat",),
    "picture": ("photo frame",),
    "painting": ("artwork",),
    "whiteboard": ("dry erase board",),
    "heater": ("radiator",),
    "blinds": ("window blinds",),
    "curtain": ("drapes",),
    "kitchen cabinet": ("kitchen cupboard",),
    "storage cabinet": ("cupboard",),
    "suitcase": ("luggage",),
    "toilet paper": ("toilet roll",),
    "paper towel": ("kitchen roll",),
    "headphones": ("headset",),
    "speaker": ("loudspeaker",),
    "keyboard": ("computer keyboard",),
    "mouse": ("computer mouse",),
    "exhaust fan": ("ventilation fan",),
    "smoke detector": ("smoke alarm",),
    "kettle": ("electric kettle",),
    "microwave": ("microwave oven",),
    "bucket": ("pail",),
    "coat hanger": ("clothes hanger",),
    "tissue box": ("box of tissues",),
    "binder": ("ring binder",),
    "bag": ("handbag",),
}

CONTAINERS = frozenset(
    {
        "cabinet",
        "kitchen cabinet",
        "storage cabinet",
        "shelf",
        "bookshelf",
        "refrigerator",
        "box",
        "basket",
        "trash can",
        "crate",
        "bucket",
        "sink",
        "rack",
        "shoe rack",
        "wardrobe",
        "drawer",
        "container",
    }
)

SURFACES = frozenset(
    {
        "table",
        "desk",
        "dining table",
        "coffee table",
        "side table",
        "bedside table",
        "nightstand",
        "counter",
        "kitchen counter",
        "shelf",
        "bookshelf",
        "cabinet",
        "kitchen cabinet",
        "storage cabinet",
        "bed",
        "sofa",
        "chair",
        "stool",
        "bench",
        "dresser",
        "refrigerator",
        "rack",
        "shoe rack",
        "windowsill",
        "tv stand",
        "ottoman",
        "washing machine",
    }
)

COVERS = frozenset(
    {
        "table",
        "desk",
        "dining table",
        "coffee table",
        "side table",
        "counter",
        "kitchen counter",
        "bed",
        "shelf",
        "sink",
        "bench",
        "chair",
        "stool",
        "sofa",
    }
)

FIXTURES = frozenset(
    {
        "window",
        "door",
        "doorframe",
        "door frame",
        "window frame",
        "windowsill",
        "curtain",
        "blinds",
        "carpet",
        "rug",
        "ceiling lamp",
        "ceiling light",
        "heater",
        "radiator",
        "whiteboard",
    }
)

RESTING_RELATIONS = frozenset({"on", "on_top_of", "under", "inside"})

ANCHOR_CLASSES: dict[str, frozenset[str]] = {
    "on": SURFACES,
    "on_top_of": SURFACES,
    "under": COVERS,
    "inside": CONTAINERS,
}

VAGUE_NAMES = frozenset(
    {"object", "objects", "item", "items", "stuff", "thing", "things", "structure", "unknown"}
)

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
SIZE_RATIO = 1.5
TALL_MARGIN = 0.15
LONG_ASPECT = 2.5
FLAT_RATIO = 0.2
ANCHOR_MIN_VOLUME = 0.02
MAX_PER_KIND = 3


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


Point = tuple[float, float, float]
ViewerPose = tuple[Point, Point]


@dataclass(frozen=True)
class View:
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


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    text: str
    group: QueryGroup
    kind: str
    targets: tuple[int, ...]
    class_names: tuple[str, ...] = ()
    anchors: tuple[int, ...] = ()
    manual: bool = False
    viewer: ViewerPose | None = None
    tags: tuple[str, ...] = ()

    @property
    def multiplicity(self) -> str:
        if not self.targets:
            return "none"
        return "unique" if len(self.targets) == 1 else "multiple"

    @property
    def family(self) -> str:
        return RELATION_FAMILIES.get(self.kind, "")

    def to_json(self) -> dict:
        return {
            "query_id": self.query_id,
            "text": self.text,
            "group": self.group.value,
            "kind": self.kind,
            "targets": list(self.targets),
            "class_names": list(self.class_names),
            "anchors": list(self.anchors),
            "manual": self.manual,
            "tags": list(self.tags),
            "viewer": None
            if self.viewer is None
            else {"position": list(self.viewer[0]), "forward": list(self.viewer[1])},
        }

    @classmethod
    def from_json(cls, raw: dict) -> EvalQuery:
        group = QueryGroup(raw["group"])
        if raw["kind"] not in KINDS[group]:
            raise ValueError(f"{raw['kind']!r} is not a kind of the {group.value} group")
        return cls(
            query_id=raw["query_id"],
            text=raw["text"],
            group=group,
            kind=raw["kind"],
            targets=tuple(int(t) for t in raw["targets"]),
            class_names=tuple(raw.get("class_names", ())),
            anchors=tuple(int(a) for a in raw.get("anchors", ())),
            manual=bool(raw.get("manual", False)),
            tags=tuple(str(t) for t in raw.get("tags", ())),
            viewer=_viewer_from_json(raw.get("viewer")),
        )


def _viewer_from_json(raw: dict | None) -> ViewerPose | None:
    if raw is None:
        return None
    position = tuple(float(v) for v in raw["position"])
    forward = tuple(float(v) for v in raw["forward"])
    if len(position) != 3 or len(forward) != 3:
        raise ValueError(f"a viewer needs a 3D position and forward: {raw!r}")
    return (position[0], position[1], position[2]), (forward[0], forward[1], forward[2])


def color_name(rgb: npt.ArrayLike) -> str:
    red, green, blue = (float(c) / 255.0 for c in np.asarray(rgb, dtype=np.float64)[:3])
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    if value < 0.2:
        return "black"
    if saturation < 0.2:
        if value > 0.75:
            return "white"
        return "gray" if value > 0.35 else "black"
    degrees = hue * 360.0
    if degrees < 15 or degrees >= 345:
        return "red"
    if degrees < 45:
        return "brown" if value < 0.6 else "orange"
    if degrees < 70:
        return "yellow"
    if degrees < 170:
        return "green"
    if degrees < 260:
        return "blue"
    if degrees < 300:
        return "purple"
    return "pink"


def frequency_band(name: str, benchmark: Sequence[str]) -> str:
    if name not in benchmark:
        return "other"
    third = len(benchmark) / 3
    position = list(benchmark).index(name)
    if position < third:
        return "head"
    return "common" if position < 2 * third else "tail"


def normalize_name(name: str) -> str:
    key = name.lower().replace("-", "").replace(" ", "").replace("_", "")
    return key[:-1] if key.endswith("s") and len(key) > 3 else key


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


def is_above(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    smaller = min(
        float(np.prod(np.maximum(o.high[:2] - o.low[:2], 1e-6))) for o in (subject, anchor)
    )
    return (
        subject.low[2] >= anchor.high[2] - ABOVE_SLACK
        and _footprint_overlap(subject, anchor) / smaller >= ABOVE_SHARE
    )


def is_below(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    return is_above(anchor, subject)


def is_on(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    return (
        abs(subject.low[2] - anchor.high[2]) <= CONTACT_GAP
        and subject.high[2] > anchor.high[2]
        and footprint_share(subject, anchor) >= SUPPORT_SHARE
    )


def is_under(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    return (
        subject.high[2] <= anchor.high[2] - UNDER_CLEARANCE
        and subject.low[2] < anchor.high[2]
        and footprint_share(subject, anchor) >= SUPPORT_SHARE
    )


def is_next_to(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    vertical = min(subject.high[2], anchor.high[2]) - max(subject.low[2], anchor.low[2])
    return box_gap(subject, anchor) <= NEXT_TO_GAP and vertical > 0.0


def is_near(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    return box_gap(subject, anchor) <= NEAR_GAP


def is_far_from(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    return box_gap(subject, anchor) >= FAR_GAP


def is_inside(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    if anchor.name not in CONTAINERS or subject.volume <= 0.0:
        return False
    low = np.maximum(subject.low, anchor.low)
    high = np.minimum(subject.high, anchor.high)
    shared = float(np.prod(np.maximum(high - low, 0.0)))
    return shared / subject.volume >= INSIDE_SHARE


def _offset(subject: TruthObject, anchor: TruthObject, view: View) -> tuple[float, float]:
    s, a = view.project(subject.centre), view.project(anchor.centre)
    return float(s[0] - a[0]), float(s[2] - a[2])


def is_left(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return lateral < -VIEW_MARGIN and abs(lateral) > abs(depth)


def is_right(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return lateral > VIEW_MARGIN and abs(lateral) > abs(depth)


def is_in_front_of(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
    if view is None:
        return False
    lateral, depth = _offset(subject, anchor, view)
    return depth < -VIEW_MARGIN and abs(depth) > abs(lateral)


def is_behind(subject: TruthObject, anchor: TruthObject, view: View | None = None) -> bool:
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


RelationTest = Callable[[TruthObject, TruthObject, View | None], bool]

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


def reference_view(anchor: TruthObject, cameras: Sequence[npt.ArrayLike]) -> View | None:
    best: tuple[float, View] | None = None
    for c2w in cameras:
        world_to_camera = np.linalg.inv(np.asarray(c2w, dtype=np.float64))
        view = View(world_to_camera)
        x, y, z = view.project(anchor.centre)
        if z <= 0.3 or abs(x / z) > 0.6 or abs(y / z) > 0.5:
            continue
        angle = float(np.hypot(x / z, y / z))
        if best is None or angle < best[0]:
            best = (angle, view)
    return None if best is None else best[1]


@dataclass(frozen=True)
class _Class:
    name: str
    objects: tuple[TruthObject, ...]

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(o.object_id for o in self.objects)


@dataclass(frozen=True)
class _Anchor:
    obj: TruthObject
    phrase: str
    qualified: bool


@dataclass(frozen=True)
class _Relation:
    kind: str
    anchors: tuple[_Anchor, ...]
    target_class: _Class
    hits: frozenset[int]
    view: View | None = None

    @property
    def phrase(self) -> str:
        if self.kind == "between":
            return f"between {self.anchors[0].phrase} and {self.anchors[1].phrase}"
        return f"{PAIR_RELATIONS[self.kind][1]} {self.anchors[0].phrase}"

    @property
    def discriminative(self) -> bool:
        return 0 < len(self.hits) < len(self.target_class.objects)


def _classes(objects: Iterable[TruthObject], benchmark: Sequence[str]) -> list[_Class]:
    grouped: dict[str, list[TruthObject]] = {}
    for obj in objects:
        if obj.name.lower() in VAGUE_NAMES or "/" in obj.name:
            continue
        grouped.setdefault(normalize_name(obj.name), []).append(obj)
    classes = []
    for members in grouped.values():
        names = Counter(o.name for o in members)
        listed = [n for n in names if n in benchmark]
        name = listed[0] if listed else names.most_common(1)[0][0]
        classes.append(_Class(name, tuple(sorted(members, key=lambda o: o.object_id))))
    return sorted(classes, key=lambda c: c.name)


def _anchors(classes: Sequence[_Class]) -> list[_Anchor]:
    anchors = []
    for cls in classes:
        if all(o.volume < ANCHOR_MIN_VOLUME for o in cls.objects):
            continue
        if len(cls.objects) == 1:
            if cls.objects[0].volume < ANCHOR_MIN_VOLUME:
                continue
            anchors.append(_Anchor(cls.objects[0], f"the {cls.name}", False))
            continue
        colors = Counter(o.color for o in cls.objects if o.color)
        for obj in cls.objects:
            if obj.color and colors[obj.color] == 1 and obj.volume >= ANCHOR_MIN_VOLUME:
                anchors.append(_Anchor(obj, f"the {obj.color} {cls.name}", True))
    return anchors


def _related_names(a: str, b: str) -> bool:
    return normalize_name(a) == normalize_name(b) or bool(_words(a) & _words(b))


def _pick[T](items: Sequence[T], limit: int, rng: np.random.Generator) -> list[T]:
    if len(items) <= limit:
        return list(items)
    return [items[int(i)] for i in sorted(rng.choice(len(items), size=limit, replace=False))]


def _query(
    group: QueryGroup,
    kind: str,
    text: str,
    targets: Iterable[int],
    class_names: Iterable[str],
    anchors: Iterable[int] = (),
    view: View | None = None,
) -> EvalQuery:
    return EvalQuery(
        query_id=f"{group.value}:{kind}:{text}",
        text=text,
        group=group,
        kind=kind,
        targets=tuple(sorted(targets)),
        class_names=tuple(class_names),
        anchors=tuple(anchors),
        viewer=None if view is None else view.pose(),
    )


def _semantic(
    classes: Sequence[_Class],
    present_labels: Iterable[str],
    benchmark: Sequence[str],
    negatives: int,
    rng: np.random.Generator,
) -> list[EvalQuery]:
    group = QueryGroup.SEMANTIC
    by_kind: dict[str, list[EvalQuery]] = {"name": [], "long_tail": [], "synonym": []}
    for cls in classes:
        kind = "name" if cls.name in benchmark else "long_tail"
        by_kind[kind].append(_query(group, kind, cls.name, cls.ids, (cls.name,)))
        for synonym in SYNONYMS.get(cls.name, ()):
            by_kind["synonym"].append(_query(group, "synonym", synonym, cls.ids, (cls.name,)))
    queries = [q for kind, found in by_kind.items() for q in _pick(found, MAX_PER_KIND, rng)]
    present = {normalize_name(label) for label in present_labels}
    present_words = {w for label in present_labels for w in _words(label)}
    absent = [
        n for n in benchmark if normalize_name(n) not in present and not (_words(n) & present_words)
    ]
    for name in _pick(absent, negatives, rng):
        queries.append(_query(group, "absent", name, (), (name,)))
    return queries


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in text.lower().replace("-", " ").split() if len(w) > 1}


def _attribute(classes: Sequence[_Class], rng: np.random.Generator) -> list[EvalQuery]:
    group = QueryGroup.ATTRIBUTE
    by_kind: dict[str, list[EvalQuery]] = {k: [] for k in KINDS[group]}
    for cls in classes:
        objects = cls.objects
        if len(objects) < 2:
            continue
        colors = Counter(o.color for o in objects if o.color)
        for color, count in sorted(colors.items()):
            if count < len(objects):
                hits = [o.object_id for o in objects if o.color == color]
                by_kind["color"].append(
                    _query(group, "color", f"the {color} {cls.name}", hits, (cls.name,))
                )
        by_volume = sorted(objects, key=lambda o: (-o.volume, o.object_id))
        if by_volume[0].volume >= SIZE_RATIO * by_volume[1].volume:
            by_kind["size"].append(
                _query(
                    group, "size", f"the large {cls.name}", (by_volume[0].object_id,), (cls.name,)
                )
            )
        if by_volume[-2].volume >= SIZE_RATIO * by_volume[-1].volume:
            by_kind["size"].append(
                _query(
                    group, "size", f"the small {cls.name}", (by_volume[-1].object_id,), (cls.name,)
                )
            )
        by_height = sorted(objects, key=lambda o: (-o.height, o.object_id))
        if by_height[0].height - by_height[1].height >= TALL_MARGIN:
            by_kind["size"].append(
                _query(
                    group, "size", f"the tall {cls.name}", (by_height[0].object_id,), (cls.name,)
                )
            )
        shapes = Counter(o.shape for o in objects)
        for shape, count in sorted(shapes.items()):
            if shape and count < len(objects):
                hits = [o.object_id for o in objects if o.shape == shape]
                by_kind["shape"].append(
                    _query(group, "shape", f"the {shape} {cls.name}", hits, (cls.name,))
                )
        for color in sorted(colors):
            same = sorted(
                (o for o in objects if o.color == color), key=lambda o: (-o.volume, o.object_id)
            )
            if (
                len(same) >= 2
                and same[0].volume >= SIZE_RATIO * same[1].volume
                and by_volume[0].object_id != same[0].object_id
            ):
                by_kind["color+size"].append(
                    _query(
                        group,
                        "color+size",
                        f"the large {color} {cls.name}",
                        (same[0].object_id,),
                        (cls.name,),
                    )
                )
    return [q for kind in KINDS[group] for q in _pick(by_kind[kind], MAX_PER_KIND, rng)]


def _relations(
    classes: Sequence[_Class], anchors: Sequence[_Anchor], cameras: Sequence[npt.ArrayLike]
) -> list[_Relation]:
    views = {a.obj.object_id: reference_view(a.obj, cameras) for a in anchors}
    relations = []
    for kind, (test, _) in PAIR_RELATIONS.items():
        allowed = ANCHOR_CLASSES.get(kind)
        for anchor in anchors:
            view = views[anchor.obj.object_id]
            if kind in VIEWER_RELATIONS and view is None:
                continue
            if allowed is not None and anchor.obj.name not in allowed:
                continue
            for cls in classes:
                if _related_names(cls.name, anchor.obj.name):
                    continue
                if kind in RESTING_RELATIONS and cls.name in FIXTURES:
                    continue
                hits = frozenset(o.object_id for o in cls.objects if test(o, anchor.obj, view))
                shown = view if kind in VIEWER_RELATIONS else None
                relations.append(_Relation(kind, (anchor,), cls, hits, shown))
    plain = [a for a in anchors if not a.qualified]
    for first, second in itertools.combinations(plain, 2):
        for cls in classes:
            if _related_names(cls.name, first.obj.name) or _related_names(
                cls.name, second.obj.name
            ):
                continue
            hits = frozenset(
                o.object_id for o in cls.objects if is_between(o, first.obj, second.obj)
            )
            relations.append(_Relation("between", (first, second), cls, hits))
    return relations


def _relation_query(
    group: QueryGroup, kind: str, text: str, relation: _Relation, hits: Iterable[int]
) -> EvalQuery:
    return _query(
        group,
        kind,
        text,
        hits,
        (relation.target_class.name,),
        tuple(a.obj.object_id for a in relation.anchors),
        relation.view,
    )


def _spatial(relations: Sequence[_Relation], rng: np.random.Generator) -> list[EvalQuery]:
    group = QueryGroup.SPATIAL
    by_kind: dict[str, list[EvalQuery]] = {k: [] for k in KINDS[group]}
    for r in relations:
        if r.discriminative and not any(a.qualified for a in r.anchors):
            text = f"the {r.target_class.name} {r.phrase}"
            by_kind[r.kind].append(_relation_query(group, r.kind, text, r, r.hits))
    return [q for kind in KINDS[group] for q in _pick(by_kind[kind], MAX_PER_KIND, rng)]


def _compositional(relations: Sequence[_Relation], rng: np.random.Generator) -> list[EvalQuery]:
    group = QueryGroup.COMPOSITIONAL
    by_kind: dict[str, list[EvalQuery]] = {k: [] for k in KINDS[group]}
    for r in relations:
        if any(a.qualified for a in r.anchors):
            if r.discriminative:
                text = f"the {r.target_class.name} {r.phrase}"
                by_kind["attribute_anchor"].append(
                    _relation_query(group, "attribute_anchor", text, r, r.hits)
                )
            continue
        colors = sorted({o.color for o in r.target_class.objects if o.color})
        for color in colors:
            colored = {o.object_id for o in r.target_class.objects if o.color == color}
            both = r.hits & colored
            if both and both != colored and both != r.hits:
                text = f"the {color} {r.target_class.name} {r.phrase}"
                by_kind["attribute+spatial"].append(
                    _relation_query(group, "attribute+spatial", text, r, both)
                )
    plain = [r for r in relations if r.hits and not any(a.qualified for a in r.anchors)]
    by_class: dict[str, list[_Relation]] = {}
    for r in plain:
        by_class.setdefault(r.target_class.name, []).append(r)
    for name, group_relations in by_class.items():
        for first, second in itertools.combinations(group_relations, 2):
            if first.kind == "between" or second.kind == "between":
                continue
            if first.anchors[0].obj.object_id == second.anchors[0].obj.object_id:
                continue
            if first.view is not None and second.view is not None:
                continue
            both = first.hits & second.hits
            if both and both != first.hits and both != second.hits:
                text = f"the {name} {first.phrase} and {second.phrase}"
                anchors = (first.anchors[0].obj.object_id, second.anchors[0].obj.object_id)
                view = first.view or second.view
                by_kind["spatial+spatial"].append(
                    _query(group, "spatial+spatial", text, both, (name,), anchors, view)
                )
    return [q for kind in KINDS[group] for q in _pick(by_kind[kind], MAX_PER_KIND, rng)]


def build_queries(
    objects: Sequence[TruthObject],
    present_labels: Iterable[str],
    benchmark: Sequence[str],
    negatives: int,
    seed: int,
    cameras: Sequence[npt.ArrayLike] = (),
) -> list[EvalQuery]:
    rng = np.random.default_rng(seed)
    labels = list(present_labels)
    classes = _classes(objects, benchmark)
    relations = _relations(classes, _anchors(classes), cameras)
    queries = [
        *_semantic(classes, labels, benchmark, negatives, rng),
        *_attribute(classes, rng),
        *_spatial(relations, rng),
        *_compositional(relations, rng),
    ]
    seen: set[str] = set()
    unique = []
    for q in queries:
        if q.query_id not in seen:
            seen.add(q.query_id)
            unique.append(q)
    return unique
