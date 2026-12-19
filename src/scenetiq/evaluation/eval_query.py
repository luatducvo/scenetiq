from __future__ import annotations

from dataclasses import dataclass

from scenetiq.evaluation.query_vocabulary import KINDS, RELATION_FAMILIES, QueryGroup

Point = tuple[float, float, float]
ViewerPose = tuple[Point, Point]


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
