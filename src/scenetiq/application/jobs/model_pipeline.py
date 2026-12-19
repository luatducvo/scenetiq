from dataclasses import dataclass

from scenetiq.application.grounding.grounding_layer import GroundingLayer
from scenetiq.application.jobs.ports import ModelParking
from scenetiq.application.perception.ports import PerceptionMethod
from scenetiq.application.reconstruction.ports import ReconstructionMethod
from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobReporter
from scenetiq.domain.reconstruction import Reconstruction
from scenetiq.domain.scene_geometry import SceneGeometry


@dataclass(frozen=True)
class PipelineResult:
    geometry: SceneGeometry
    reconstruction: Reconstruction


class ModelPipeline:
    def __init__(
        self,
        reconstruction: ReconstructionMethod,
        perception: PerceptionMethod,
        grounding: GroundingLayer,
        parking: ModelParking,
    ) -> None:
        self.reconstruction = reconstruction
        self.perception = perception
        self.grounding = grounding
        self.parking = parking

    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction:
        return self.run_layers(capture, reporter).reconstruction

    def run_layers(self, capture: Capture, reporter: JobReporter) -> PipelineResult:
        image_paths = [view.path for view in capture.views]
        with self.parking.parked():
            scene = self.reconstruction.run(capture.views, reporter)
            instance_map = self.perception.run(scene, image_paths, reporter)
        grounded = self.grounding.run(scene, instance_map, image_paths, reporter)
        reconstruction = Reconstruction(
            points=scene.points,
            colors=scene.colors,
            instance_ids=grounded.instance_ids,
            cameras=scene.views.cameras,
            instances=grounded.instances,
            crops=grounded.crops,
        )
        return PipelineResult(scene, reconstruction)
