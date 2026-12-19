from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray


class Aspect(StrEnum):
    IDENTITY = "identity"
    APPEARANCE = "appearance"
    MATERIAL = "material"
    USE = "use"


@dataclass(frozen=True)
class Caption:
    name: str
    synonyms: tuple[str, ...] = ()
    identity: str = ""
    appearance: str = ""
    material: str = ""
    use: str = ""

    def description(self, aspect: Aspect) -> str:
        return getattr(self, aspect.value)

    def descriptions(self) -> dict[Aspect, str]:
        return {a: self.description(a) for a in Aspect if self.description(a)}


@dataclass(frozen=True, eq=False)
class EmbeddedCaption:
    caption: Caption
    embeddings: dict[Aspect, FloatArray]


@dataclass
class Instance:
    instance_id: int
    centroid: FloatArray
    bbox_min: FloatArray
    bbox_max: FloatArray
    caption: Caption
    caption_embeddings: dict[Aspect, FloatArray]
    image_embedding: FloatArray | None = None
    point_count: int = 0
    confidence: float = 1.0
    color: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if not self.caption_embeddings:
            raise ValueError(f"Instance {self.instance_id} has no Caption embeddings")


def build_instances(
    points: FloatArray,
    instance_ids: npt.NDArray[np.int32],
    embeddings: dict[int, FloatArray],
    captions: dict[int, EmbeddedCaption],
    confidences: dict[int, float] | None = None,
    colors: npt.NDArray[np.uint8] | None = None,
) -> list[Instance]:
    instances: list[Instance] = []
    for iid in np.unique(instance_ids):
        if iid < 0:
            continue
        inside = instance_ids == iid
        member = points[inside]
        embedded = captions.get(int(iid))
        if embedded is None:
            raise ValueError(f"Instance {iid} has no Caption")
        instances.append(
            Instance(
                instance_id=int(iid),
                centroid=member.mean(axis=0).astype(np.float32),
                bbox_min=member.min(axis=0).astype(np.float32),
                bbox_max=member.max(axis=0).astype(np.float32),
                image_embedding=embeddings.get(int(iid)),
                caption=embedded.caption,
                caption_embeddings=dict(embedded.embeddings),
                point_count=len(member),
                confidence=1.0 if confidences is None else confidences.get(int(iid), 0.0),
                color=None if colors is None else median_color(colors[inside]),
            )
        )
    return instances


def median_color(colors: npt.NDArray[np.uint8]) -> tuple[int, int, int] | None:
    if not len(colors):
        return None
    r, g, b = np.median(np.asarray(colors, dtype=np.float64)[:, :3], axis=0).round().astype(int)
    return int(r), int(g), int(b)
