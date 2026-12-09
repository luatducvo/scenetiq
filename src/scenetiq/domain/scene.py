from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt

from scenetiq.domain.jobs import JobStatus

FloatArray = npt.NDArray[np.float32]


class Stage(StrEnum):
    RECONSTRUCTING = "reconstructing"
    FUSING = "fusing"
    ALIGNING = "aligning"
    SUPERPOINTS = "superpoints"
    MASKING = "masking"
    MERGING = "merging"
    EMBEDDING = "embedding"
    CAPTIONING = "captioning"


@dataclass(frozen=True)
class View:
    path: Path


@dataclass(frozen=True)
class Capture:
    views: list[View]


@dataclass(frozen=True)
class Camera:
    cam_to_world: FloatArray
    intrinsics: FloatArray
    width: int
    height: int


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
    embedding: FloatArray | None = None
    point_count: int = 0
    confidence: float = 1.0
    color: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if not self.caption_embeddings:
            raise ValueError(f"Instance {self.instance_id} has no Caption embeddings")


@dataclass
class Reconstruction:
    points: FloatArray
    colors: npt.NDArray[np.uint8]
    instance_ids: npt.NDArray[np.int32]
    cameras: list[Camera] = field(default_factory=list)
    instances: list[Instance] = field(default_factory=list)
    crops: dict[int, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneRecord:
    scene_id: str
    job_id: str
    name: str
    created_at: str
    status: JobStatus
    stage: str | None
    error: str | None
    started_at: str | None = None
    finished_at: str | None = None
    instance_count: int | None = None
