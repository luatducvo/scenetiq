from contextlib import AbstractContextManager

from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobReporter
from scenetiq.domain.reconstruction import Reconstruction
from scenetiq.grounding.layer import GroundingLayer
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.models.resident_model import Parkable, all_parked
from scenetiq.perception.layer import PerceptionMethod
from scenetiq.reconstruction.layer import ReconstructionMethod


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
