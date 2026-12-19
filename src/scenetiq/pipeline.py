from contextlib import AbstractContextManager
from typing import Protocol

from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobReporter
from scenetiq.domain.reconstruction import Reconstruction
from scenetiq.grounding.layer import GroundingLayer
from scenetiq.perception.ports import PerceptionMethod
from scenetiq.reconstruction.ports import ReconstructionMethod


class ModelParking(Protocol):
    def parked(self) -> AbstractContextManager[None]: ...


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
        image_paths = [view.path for view in capture.views]
        with self.parking.parked():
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
