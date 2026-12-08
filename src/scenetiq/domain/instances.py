from __future__ import annotations

import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import EmbeddedCaption, FloatArray, Instance


def build_instances(
    points: FloatArray,
    instance_ids: npt.NDArray[np.int32],
    embeddings: dict[int, FloatArray],
    captions: dict[int, EmbeddedCaption],
    confidences: dict[int, float] | None = None,
) -> list[Instance]:
    instances: list[Instance] = []
    for iid in np.unique(instance_ids):
        if iid < 0:
            continue
        member = points[instance_ids == iid]
        embedded = captions.get(int(iid))
        if embedded is None:
            raise ValueError(f"Instance {iid} has no Caption")
        instances.append(
            Instance(
                instance_id=int(iid),
                centroid=member.mean(axis=0).astype(np.float32),
                bbox_min=member.min(axis=0).astype(np.float32),
                bbox_max=member.max(axis=0).astype(np.float32),
                embedding=embeddings.get(int(iid)),
                caption=embedded.caption,
                caption_embeddings=dict(embedded.embeddings),
                point_count=len(member),
                confidence=1.0 if confidences is None else confidences.get(int(iid), 0.0),
            )
        )
    return instances
