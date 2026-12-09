from contextlib import AbstractContextManager

from scenetiq.config import PERCEPTION_METHODS, RECONSTRUCTION_METHODS
from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Capture, Reconstruction
from scenetiq.grounding.layer import GroundingLayer
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.models.resident_model import Parkable, all_parked
from scenetiq.perception.layer import (
    MaskClusteringPerception,
    Masker,
    PerceptionMethod,
    SuperpointPerception,
)
from scenetiq.reconstruction.alignment import UpEstimator
from scenetiq.reconstruction.layer import (
    CloudReconstruction,
    FusedReconstruction,
    ReconstructionMethod,
    Reconstructor,
)


class ModelPipeline:
    def __init__(
        self,
        reconstruction: ReconstructionMethod,
        perception: PerceptionMethod,
        grounding: GroundingLayer,
        resident: tuple[Parkable, ...] = (),
    ) -> None:
        self.reconstruction = reconstruction
        self.perception = perception
        self.grounding = grounding
        self.resident = resident

    def resident_parked(self) -> AbstractContextManager[None]:
        return all_parked(self.resident)

    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction:
        free_gpu_memory()
        image_paths = [view.path for view in capture.views]
        with self.resident_parked():
            scene = self.reconstruction.run(capture.views, reporter)
            instance_map = self.perception.run(scene, image_paths, reporter)
        grounded = self.grounding.run(scene, instance_map, image_paths, reporter)
        return Reconstruction(
            points=scene.points,
            colors=scene.colors,
            instance_ids=grounded.instance_ids,
            cameras=scene.views.cameras,
            instances=grounded.instances,
            crops=grounded.crops,
        )


def choose_reconstruction(
    name: str, reconstructor: Reconstructor, up_estimator: UpEstimator
) -> ReconstructionMethod:
    if name == "fused":
        return FusedReconstruction(reconstructor, up_estimator)
    if name == "cloud":
        return CloudReconstruction(reconstructor, up_estimator)
    raise ValueError(f"reconstruction must be one of {RECONSTRUCTION_METHODS}, got {name!r}")


def choose_perception(name: str, masker: Masker) -> PerceptionMethod:
    if name == "superpoint":
        return SuperpointPerception(masker)
    if name == "maskclustering":
        return MaskClusteringPerception(masker)
    raise ValueError(f"perception must be one of {PERCEPTION_METHODS}, got {name!r}")
