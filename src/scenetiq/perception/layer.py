from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Stage
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.perception.cloud_superpoints import cloud_superpoints
from scenetiq.perception.confidence import instance_confidence
from scenetiq.perception.instance_map import InstanceMap
from scenetiq.perception.mask_clustering import ClusterSettings, cluster_masks
from scenetiq.perception.masking import ViewMasks
from scenetiq.perception.merging import MergeSettings, merge_instances
from scenetiq.perception.superpoints import K_THRESH, MIN_VERTS, mesh_superpoints
from scenetiq.perception.view_choice import masks_for_views
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.view_data import ViewData


@dataclass(frozen=True)
class PerceptionSettings:
    k_thresh: float = K_THRESH
    min_verts: int = MIN_VERTS
    merge: MergeSettings = field(default_factory=MergeSettings)
    mask_views: int | None = None


class Masker(Protocol):
    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]: ...


class PerceptionMethod(Protocol):
    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap: ...


def superpoints(scene: SceneGeometry, settings: PerceptionSettings) -> np.ndarray:
    if len(scene.triangles) == 0:
        centres = np.stack([camera.cam_to_world[:3, 3] for camera in scene.views.cameras])
        return cloud_superpoints(scene.points, centres, settings.k_thresh, settings.min_verts)
    return mesh_superpoints(scene.points, scene.triangles, settings.k_thresh, settings.min_verts)


def merge(
    scene: SceneGeometry,
    primitives: np.ndarray,
    view_masks: list[ViewMasks],
    settings: PerceptionSettings,
) -> InstanceMap:
    ids = merge_instances(scene.points, primitives, scene.views, view_masks, settings.merge)
    return InstanceMap(ids, instance_confidence(scene.points, ids, scene.views, view_masks))


class SuperpointPerception:
    def __init__(self, masker: Masker, settings: PerceptionSettings | None = None) -> None:
        self.masker = masker
        self.settings = settings or PerceptionSettings()

    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap:
        reporter.stage(Stage.SUPERPOINTS)
        primitives = superpoints(scene, self.settings)

        reporter.stage(Stage.MASKING)
        view_masks = masks_for_views(
            self.masker,
            scene.points,
            scene.views,
            image_paths,
            reporter.progress(len(scene.views)),
            self.settings.mask_views,
        )

        reporter.stage(Stage.MERGING)
        instance_map = merge(scene, primitives, view_masks, self.settings)
        free_gpu_memory()
        return instance_map


class MaskClusteringPerception:
    def __init__(
        self,
        masker: Masker,
        settings: ClusterSettings | None = None,
        mask_views: int | None = None,
    ) -> None:
        self.masker = masker
        self.settings = settings or ClusterSettings()
        self.mask_views = mask_views

    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap:
        reporter.stage(Stage.MASKING)
        view_masks = masks_for_views(
            self.masker,
            scene.points,
            scene.views,
            image_paths,
            reporter.progress(len(scene.views)),
            self.mask_views,
        )

        reporter.stage(Stage.MERGING)
        instance_map = cluster_masks(scene.points, scene.views, view_masks, self.settings)
        free_gpu_memory()
        return instance_map
