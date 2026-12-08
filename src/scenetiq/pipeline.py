from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Capture, Reconstruction
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.perception.layer import PerceptionLayer
from scenetiq.reconstruction.layer import ReconstructionLayer
from scenetiq.understanding.layer import UnderstandingLayer


class ModelPipeline:
    def __init__(
        self,
        reconstruction: ReconstructionLayer,
        perception: PerceptionLayer,
        understanding: UnderstandingLayer,
    ) -> None:
        self.reconstruction = reconstruction
        self.perception = perception
        self.understanding = understanding

    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction:
        free_gpu_memory()
        image_paths = [view.path for view in capture.views]
        scene = self.reconstruction.run(capture.views, reporter)
        instance_map = self.perception.run(scene, image_paths, reporter)
        understood = self.understanding.run(scene, instance_map, image_paths, reporter)
        return Reconstruction(
            points=scene.points,
            colors=scene.colors,
            instance_ids=understood.instance_ids,
            cameras=scene.views.cameras,
            instances=understood.instances,
        )
