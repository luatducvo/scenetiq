from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Stage
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.perception.instance_map import InstanceMap
from scenetiq.perception.mask_clustering import ClusterSettings, cluster_masks
from scenetiq.perception.masking import ViewMasks
from scenetiq.perception.view_choice import masks_for_views
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.view_data import ViewData


class Masker(Protocol):
    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]: ...


class PerceptionMethod(Protocol):
    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap: ...


class PerceptionLayer:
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
