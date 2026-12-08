from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Stage
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.perception.confidence import instance_confidence
from scenetiq.perception.masking import ViewMasks
from scenetiq.perception.merging import MergeSettings, merge_instances
from scenetiq.perception.superpoints import K_THRESH, MIN_VERTS, mesh_superpoints
from scenetiq.reconstruction.layer import SceneGeometry
from scenetiq.reconstruction.view_data import ViewData


@dataclass
class InstanceMap:
    instance_ids: np.ndarray
    confidences: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceptionSettings:
    k_thresh: float = K_THRESH
    min_verts: int = MIN_VERTS
    merge: MergeSettings = field(default_factory=MergeSettings)


class Masker(Protocol):
    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]: ...


def superpoints(scene: SceneGeometry, settings: PerceptionSettings) -> np.ndarray:
    return mesh_superpoints(scene.points, scene.triangles, settings.k_thresh, settings.min_verts)


def merge(
    scene: SceneGeometry,
    primitives: np.ndarray,
    view_masks: list[ViewMasks],
    settings: PerceptionSettings,
) -> InstanceMap:
    ids = merge_instances(scene.points, primitives, scene.views, view_masks, settings.merge)
    return InstanceMap(ids, instance_confidence(scene.points, ids, scene.views, view_masks))


class PerceptionLayer:
    def __init__(self, masker: Masker, settings: PerceptionSettings | None = None) -> None:
        self.masker = masker
        self.settings = settings or PerceptionSettings()

    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap:
        reporter.stage(Stage.SUPERPOINTS)
        primitives = superpoints(scene, self.settings)

        reporter.stage(Stage.MASKING)
        view_masks = self.masker.masks_for(
            scene.views, image_paths, reporter.progress(len(scene.views))
        )

        reporter.stage(Stage.MERGING)
        instance_map = merge(scene, primitives, view_masks, self.settings)
        free_gpu_memory()
        return instance_map
