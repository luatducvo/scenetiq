from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scenetiq.application.grounding.ports import ImageEncoder
from scenetiq.application.grounding.view_planning import ViewPlans, crop_box, photo_pixels
from scenetiq.domain.arrays import FloatArray, l2_normalize
from scenetiq.domain.scene_geometry import ViewData

MASK_FILL = (127, 127, 127)
_EXPANSIONS = (0.1, 0.4)
_MASKED_WEIGHT = 0.5


def embed_instances(
    plans: ViewPlans,
    view_data: ViewData,
    image_paths: Sequence[Path],
    encoder: ImageEncoder,
) -> dict[int, FloatArray]:
    from PIL import Image

    crops: list = []
    owners: list[int] = []
    masked: list[bool] = []
    for seen in photo_pixels(plans, image_paths, view_data.cameras):
        photo = seen.photo
        for expand in _EXPANSIONS:
            box = crop_box(seen.u, seen.v, expand, photo.width, photo.height, min_size=16)
            crops.append(photo.crop(box))
            owners.append(seen.instance_id)
            masked.append(False)
        if seen.mask is not None:
            tight = min(_EXPANSIONS)
            box = crop_box(seen.u, seen.v, tight, photo.width, photo.height, min_size=16)
            crop = photo.crop(box)
            fill = Image.new("RGB", crop.size, MASK_FILL)
            crops.append(Image.composite(crop, fill, seen.mask.crop(box)))
            owners.append(seen.instance_id)
            masked.append(True)

    if not crops:
        return {}
    feats = encoder.encode_images(crops)
    owner_arr = np.asarray(owners)
    masked_arr = np.asarray(masked)
    embeddings: dict[int, FloatArray] = {}
    for iid in plans:
        own = owner_arr == iid
        if not np.any(own):
            continue
        embedding = l2_normalize(feats[own & ~masked_arr].mean(axis=0))
        if np.any(own & masked_arr):
            inside = l2_normalize(feats[own & masked_arr].mean(axis=0))
            embedding = l2_normalize(_MASKED_WEIGHT * inside + (1 - _MASKED_WEIGHT) * embedding)
        embeddings[iid] = embedding
    return embeddings
