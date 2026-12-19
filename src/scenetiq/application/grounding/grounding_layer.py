from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scenetiq.application.grounding.captioning import caption_instances, embed_descriptions
from scenetiq.application.grounding.instance_crops import marked_crops
from scenetiq.application.grounding.instance_embedding import embed_instances
from scenetiq.application.grounding.ports import Captioner, DocumentEncoder, ImageEncoder
from scenetiq.application.grounding.view_planning import plan_views
from scenetiq.domain.instance import Instance, build_instances
from scenetiq.domain.instance_map import InstanceMap
from scenetiq.domain.job import JobReporter, Stage
from scenetiq.domain.scene_geometry import SceneGeometry


@dataclass
class GroundedScene:
    instance_ids: np.ndarray
    instances: list[Instance]
    crops: dict[int, bytes] = field(default_factory=dict)


class GroundingLayer:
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
    ) -> GroundedScene:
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
            scene.points,
            instance_ids,
            embeddings,
            caption_data,
            instance_map.confidences,
            scene.colors,
        )
        kept = {iid: plan for iid, plan in plans.items() if iid in embeddings}
        crops = marked_crops(kept, image_paths, scene.views.cameras)
        return GroundedScene(instance_ids, instances, crops)
