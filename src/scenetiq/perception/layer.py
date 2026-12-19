from collections.abc import Sequence
from pathlib import Path

from scenetiq.domain.instance_map import InstanceMap
from scenetiq.domain.job import JobReporter, Stage
from scenetiq.domain.scene_geometry import SceneGeometry
from scenetiq.perception.mask_clustering import ClusterSettings, cluster_masks
from scenetiq.perception.ports import Masker
from scenetiq.perception.view_choice import masks_for_views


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
        return cluster_masks(scene.points, scene.views, view_masks, self.settings)
