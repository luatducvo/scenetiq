from scenetiq.application.reconstruction.gravity_alignment import gravity_align
from scenetiq.application.reconstruction.point_cloud_fusion import depth_point_cloud
from scenetiq.application.reconstruction.ports import PlaneFinder, Reconstructor, UpEstimator
from scenetiq.domain.capture import View
from scenetiq.domain.job import JobReporter, Stage
from scenetiq.domain.scene_geometry import FusedGeometry, SceneGeometry, ViewData

VOXEL_SIZE = 0.015


def align_scene(
    geometry: FusedGeometry,
    view_data: ViewData,
    up_estimator: UpEstimator,
    plane_finder: PlaneFinder,
    point_spacing: float,
    reporter: JobReporter,
) -> SceneGeometry:
    reporter.stage(Stage.ALIGNING)
    geometry, view_data, aligned = gravity_align(geometry, view_data, up_estimator, plane_finder)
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


class ReconstructionLayer:
    def __init__(
        self,
        reconstructor: Reconstructor,
        up_estimator: UpEstimator,
        plane_finder: PlaneFinder,
        voxel_size: float = VOXEL_SIZE,
    ) -> None:
        self.reconstructor = reconstructor
        self.up_estimator = up_estimator
        self.plane_finder = plane_finder
        self.voxel_size = voxel_size

    def run(self, views: list[View], reporter: JobReporter) -> SceneGeometry:
        reporter.stage(Stage.RECONSTRUCTING)
        view_data = self.reconstructor.reconstruct(views)
        reporter.note(f"Reconstructed {len(views)} Views.")

        reporter.stage(Stage.FUSING)
        cloud = depth_point_cloud(view_data, self.voxel_size)
        geometry = FusedGeometry(
            vertices=cloud.points, colors=cloud.colors, triangles=cloud.triangles
        )
        return align_scene(
            geometry,
            view_data,
            self.up_estimator,
            self.plane_finder,
            self.voxel_size,
            reporter,
        )
