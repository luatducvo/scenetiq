from collections.abc import Sequence
from pathlib import Path

import numpy.typing as npt

from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Stage, View
from scenetiq.evaluation.inputs import mesh_scene, truth_instance_map
from scenetiq.perception.instance_map import InstanceMap
from scenetiq.reconstruction.layer import Reconstructor
from scenetiq.reconstruction.scene_geometry import SceneGeometry


class TruthReconstruction:
    def __init__(
        self,
        reconstructor: Reconstructor,
        vertices: npt.ArrayLike,
        colors: npt.ArrayLike,
        triangles: npt.ArrayLike,
    ) -> None:
        self.reconstructor = reconstructor
        self.vertices = vertices
        self.colors = colors
        self.triangles = triangles

    def run(self, views: list[View], reporter: JobReporter) -> SceneGeometry:
        reporter.stage(Stage.RECONSTRUCTING)
        view_data = self.reconstructor.reconstruct(views)
        return mesh_scene(self.vertices, self.colors, self.triangles, view_data)


class TruthPerception:
    def __init__(self, instance: npt.ArrayLike) -> None:
        self.instance = instance

    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap:
        return truth_instance_map(self.instance)
