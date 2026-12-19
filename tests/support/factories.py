import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray, l2_normalize
from scenetiq.domain.instance import Aspect, Caption, Instance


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
    if caption_embeddings is None:
        caption_embeddings = {Aspect.IDENTITY: vector(1.0) if embedding is None else embedding}
    return Instance(
        instance_id=instance_id,
        centroid=((low + high) / 2).astype(np.float32),
        bbox_min=low,
        bbox_max=high,
        caption=Caption("object", identity="An object.") if caption is None else caption,
        caption_embeddings=caption_embeddings,
        image_embedding=embedding,
    )
