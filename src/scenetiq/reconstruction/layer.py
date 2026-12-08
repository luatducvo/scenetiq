from typing import Protocol

from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Stage, View
from scenetiq.reconstruction.alignment import UpEstimator, gravity_align
from scenetiq.reconstruction.fusion import VOXEL_SIZE, fuse
from scenetiq.reconstruction.point_cloud import depth_point_cloud
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.view_data import FusedGeometry, ViewData

CLOUD_VOXEL_SIZE = 0.015


class Reconstructor(Protocol):
    def reconstruct(self, views: list[View]) -> ViewData: ...


class ReconstructionMethod(Protocol):
    def run(self, views: list[View], reporter: JobReporter) -> SceneGeometry: ...


def align_scene(
    geometry: FusedGeometry,
    view_data: ViewData,
    up_estimator: UpEstimator,
    point_spacing: float,
    reporter: JobReporter,
) -> SceneGeometry:
    reporter.stage(Stage.ALIGNING)
    geometry, view_data, aligned = gravity_align(geometry, view_data, up_estimator)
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
        point_spacing=point_spacing,
        gravity_aligned=aligned,
    )


class DepthReconstruction:
    def __init__(
        self, reconstructor: Reconstructor, up_estimator: UpEstimator, voxel_size: float
    ) -> None:
        self.reconstructor = reconstructor
        self.up_estimator = up_estimator
        self.voxel_size = voxel_size

    def geometry(self, view_data: ViewData) -> FusedGeometry:
        raise NotImplementedError

    def run(self, views: list[View], reporter: JobReporter) -> SceneGeometry:
        reporter.stage(Stage.RECONSTRUCTING)
        view_data = self.reconstructor.reconstruct(views)
        reporter.note(f"Reconstructed {len(views)} Views.")

        reporter.stage(Stage.FUSING)
        geometry = self.geometry(view_data)
        return align_scene(geometry, view_data, self.up_estimator, self.voxel_size, reporter)


class FusedReconstruction(DepthReconstruction):
    def __init__(
        self,
        reconstructor: Reconstructor,
        up_estimator: UpEstimator,
        voxel_size: float = VOXEL_SIZE,
    ) -> None:
        super().__init__(reconstructor, up_estimator, voxel_size)

    def geometry(self, view_data: ViewData) -> FusedGeometry:
        return fuse(view_data, self.voxel_size)


class CloudReconstruction(DepthReconstruction):
    def __init__(
        self,
        reconstructor: Reconstructor,
        up_estimator: UpEstimator,
        voxel_size: float = CLOUD_VOXEL_SIZE,
    ) -> None:
        super().__init__(reconstructor, up_estimator, voxel_size)

    def geometry(self, view_data: ViewData) -> FusedGeometry:
        cloud = depth_point_cloud(view_data, self.voxel_size)
        return FusedGeometry(vertices=cloud.points, colors=cloud.colors, triangles=cloud.triangles)
