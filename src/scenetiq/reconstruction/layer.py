from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import FloatArray, Stage, View
from scenetiq.reconstruction.alignment import UpEstimator, gravity_align
from scenetiq.reconstruction.fusion import VOXEL_SIZE, fuse
from scenetiq.reconstruction.view_data import ViewData


@dataclass
class SceneGeometry:
    points: FloatArray
    colors: npt.NDArray[np.uint8]
    triangles: npt.NDArray[np.int32]
    views: ViewData
    point_spacing: float
    gravity_aligned: bool


class Reconstructor(Protocol):
    def reconstruct(self, views: list[View]) -> ViewData: ...


class ReconstructionLayer:
    def __init__(
        self,
        reconstructor: Reconstructor,
        up_estimator: UpEstimator,
        voxel_size: float = VOXEL_SIZE,
    ) -> None:
        self.reconstructor = reconstructor
        self.up_estimator = up_estimator
        self.voxel_size = voxel_size

    def run(self, views: list[View], reporter: JobReporter) -> SceneGeometry:
        reporter.stage(Stage.RECONSTRUCTING)
        view_data = self.reconstructor.reconstruct(views)
        reporter.note(f"Reconstructed {len(views)} Views.")

        reporter.stage(Stage.FUSING)
        geometry = fuse(view_data, self.voxel_size)

        reporter.stage(Stage.ALIGNING)
        geometry, view_data, aligned = gravity_align(geometry, view_data, self.up_estimator)
        if not aligned:
            reporter.note(
                "The Scene could not be aligned to gravity: its Views did not agree on up, "
                "so above, below, on, under, tallest and lowest may be wrong."
            )
        return SceneGeometry(
            points=geometry.vertices,
            colors=geometry.colors,
            triangles=geometry.triangles,
            views=view_data,
            point_spacing=self.voxel_size,
            gravity_aligned=aligned,
        )
