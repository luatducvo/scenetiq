from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scenetiq.domain.instances import build_instances
from scenetiq.domain.jobs import JobReporter
from scenetiq.domain.scene import Instance, Stage
from scenetiq.perception.layer import InstanceMap
from scenetiq.reconstruction.layer import SceneGeometry
from scenetiq.understanding.captioning import (
    Captioner,
    DocumentEncoder,
    caption_instances,
    embed_descriptions,
)
from scenetiq.understanding.embedding import ImageEncoder, embed_instances, plan_views


@dataclass
class SceneUnderstanding:
    instance_ids: np.ndarray
    instances: list[Instance]


class UnderstandingLayer:
    def __init__(
        self,
        image_encoder: ImageEncoder,
        captioner: Captioner,
        caption_encoder: DocumentEncoder,
    ) -> None:
        self.image_encoder = image_encoder
        self.captioner = captioner
        self.caption_encoder = caption_encoder

    def run(
        self,
        scene: SceneGeometry,
        instance_map: InstanceMap,
        image_paths: Sequence[Path],
        reporter: JobReporter,
    ) -> SceneUnderstanding:
        reporter.stage(Stage.EMBEDDING)
        instance_ids = instance_map.instance_ids
        plans = plan_views(scene.points, instance_ids, scene.views, scene.point_spacing)
        embeddings = embed_instances(plans, scene.views, image_paths, self.image_encoder)
        found = len(np.unique(instance_ids[instance_ids >= 0]))
        unseen = np.isin(instance_ids, list(embeddings), invert=True)
        instance_ids = np.where(unseen, -1, instance_ids).astype(np.int32)
        reporter.note(
            f"Found {len(embeddings)} Instances; dropped {found - len(embeddings)} "
            "that no View sees well enough."
        )

        reporter.stage(Stage.CAPTIONING)
        caption_plans = {iid: plan for iid, plan in plans.items() if iid in embeddings and plan}
        captions, generation = caption_instances(
            caption_plans,
            image_paths,
            scene.views.cameras,
            self.captioner,
            reporter.progress(len(caption_plans)),
        )
        caption_data = embed_descriptions(captions, self.caption_encoder)
        reporter.note(f"Captioned {len(captions)} Instances: {generation.summary()}.")
        instances = build_instances(
            scene.points, instance_ids, embeddings, caption_data, instance_map.confidences
        )
        return SceneUnderstanding(instance_ids, instances)
