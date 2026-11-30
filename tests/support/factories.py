import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import Aspect, Caption, FloatArray, Instance
from scenetiq.domain.vectors import l2_normalize


def vector(*components: float) -> FloatArray:
    return l2_normalize(np.asarray(components, dtype=np.float32))


def make_instance(
    instance_id: int,
    bbox_min: npt.ArrayLike = (0.0, 0.0, 0.0),
    bbox_max: npt.ArrayLike = (1.0, 1.0, 1.0),
    embedding: FloatArray | None = None,
    caption: Caption | None = None,
    caption_embeddings: dict[Aspect, FloatArray] | None = None,
) -> Instance:
    low = np.asarray(bbox_min, dtype=np.float32)
    high = np.asarray(bbox_max, dtype=np.float32)
    return Instance(
        instance_id=instance_id,
        centroid=((low + high) / 2).astype(np.float32),
        bbox_min=low,
        bbox_max=high,
        embedding=embedding,
        caption=caption,
        caption_embeddings=caption_embeddings or {},
    )
