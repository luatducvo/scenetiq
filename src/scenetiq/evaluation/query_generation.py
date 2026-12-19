from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.evaluation.eval_query import EvalQuery
from scenetiq.evaluation.query_vocabulary import (
    ANCHOR_CLASSES,
    FIXTURES,
    KINDS,
    RESTING_RELATIONS,
    SYNONYMS,
    VAGUE_NAMES,
    QueryGroup,
    normalize_name,
)
from scenetiq.evaluation.truth_relations import (
    PAIR_RELATIONS,
    VIEWER_RELATIONS,
    TruthObject,
    TruthView,
    is_between,
    reference_view,
)

SIZE_RATIO = 1.5
TALL_MARGIN = 0.15
ANCHOR_MIN_VOLUME = 0.02
MAX_PER_KIND = 3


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
    view: TruthView | None = None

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
    view: TruthView | None = None,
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
