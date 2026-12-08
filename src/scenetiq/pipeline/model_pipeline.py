from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from scenetiq.domain.instances import build_instances
from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Capture, Reconstruction, Stage, View
from scenetiq.pipeline.gpu_memory import free_gpu_memory
from scenetiq.pipeline.stages.alignment import UpEstimator, gravity_align
from scenetiq.pipeline.stages.captioning import (
    Captioner,
    DocumentEncoder,
    caption_instances,
    embed_descriptions,
)
from scenetiq.pipeline.stages.confidence import instance_confidence
from scenetiq.pipeline.stages.embedding import ImageEncoder, embed_instances, plan_views
from scenetiq.pipeline.stages.fusion import VOXEL_SIZE, fuse
from scenetiq.pipeline.stages.masking import ViewMasks
from scenetiq.pipeline.stages.merging import merge_instances
from scenetiq.pipeline.stages.superpoints import mesh_superpoints
from scenetiq.pipeline.view_data import ViewData


class Reconstructor(Protocol):
    def reconstruct(self, views: list[View]) -> ViewData: ...


class Masker(Protocol):
    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]: ...


class ModelPipeline:
    def __init__(
        self,
        reconstructor: Reconstructor,
        masker: Masker,
        up_estimator: UpEstimator,
        image_encoder: ImageEncoder,
        captioner: Captioner,
        caption_encoder: DocumentEncoder,
    ) -> None:
        self.reconstructor = reconstructor
        self.masker = masker
        self.up_estimator = up_estimator
        self.image_encoder = image_encoder
        self.captioner = captioner
        self.caption_encoder = caption_encoder

    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction:
        free_gpu_memory()

        reporter.stage(Stage.RECONSTRUCTING)
        view_data = self.reconstructor.reconstruct(capture.views)
        reporter.note(f"Reconstructed {len(capture.views)} Views.")

        reporter.stage(Stage.FUSING)
        geometry = fuse(view_data)

        reporter.stage(Stage.ALIGNING)
        geometry, view_data, aligned = gravity_align(geometry, view_data, self.up_estimator)
        if not aligned:
            reporter.note(
                "The Scene could not be aligned to gravity: its Views did not agree on up, "
                "so above, below, on, under, tallest and lowest may be wrong."
            )
        points = geometry.vertices

        reporter.stage(Stage.SUPERPOINTS)
        primitive_ids = mesh_superpoints(points, geometry.triangles)

        reporter.stage(Stage.MASKING)
        image_paths = [v.path for v in capture.views]
        view_masks = self.masker.masks_for(
            view_data, image_paths, reporter.progress(len(view_data.images))
        )

        reporter.stage(Stage.MERGING)
        instance_ids = merge_instances(points, primitive_ids, view_data, view_masks)
        confidences = instance_confidence(points, instance_ids, view_data, view_masks)
        free_gpu_memory()

        reporter.stage(Stage.EMBEDDING)
        plans = plan_views(points, instance_ids, view_data, VOXEL_SIZE)
        embeddings = embed_instances(plans, view_data, image_paths, self.image_encoder)
        merged = len(np.unique(instance_ids[instance_ids >= 0]))
        unseen = np.isin(instance_ids, list(embeddings), invert=True)
        instance_ids = np.where(unseen, -1, instance_ids).astype(np.int32)
        reporter.note(
            f"Found {len(embeddings)} Instances; dropped {merged - len(embeddings)} "
            "that no View sees well enough."
        )

        reporter.stage(Stage.CAPTIONING)
        caption_plans = {iid: plan for iid, plan in plans.items() if iid in embeddings and plan}
        captions, generation = caption_instances(
            caption_plans,
            image_paths,
            view_data.cameras,
            self.captioner,
            reporter.progress(len(caption_plans)),
        )
        caption_data = embed_descriptions(captions, self.caption_encoder)
        reporter.note(f"Captioned {len(captions)} Instances: {generation.summary()}.")

        return Reconstruction(
            points=points,
            colors=geometry.colors,
            instance_ids=instance_ids,
            cameras=view_data.cameras,
            instances=build_instances(points, instance_ids, embeddings, caption_data, confidences),
        )
