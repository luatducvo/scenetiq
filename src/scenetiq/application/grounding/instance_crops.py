import io
from collections.abc import Sequence
from pathlib import Path

from scenetiq.application.grounding.view_planning import ViewPlans, crop_box, photo_pixels
from scenetiq.domain.camera import Camera

CROP_LONG_SIDE = 448

_CONTEXT = 0.4
_MARK = 0.05
_MARK_COLOR = (255, 0, 0)
_MIN_CROP = 32
_JPEG_QUALITY = 90


def marked_crops(
    plans: ViewPlans, image_paths: Sequence[Path], cameras: Sequence[Camera]
) -> dict[int, bytes]:
    from PIL import ImageDraw

    best = {iid: plan[:1] for iid, plan in plans.items() if plan}
    crops: dict[int, bytes] = {}
    for seen in photo_pixels(best, image_paths, cameras):
        photo = seen.photo
        left, top, right, bottom = crop_box(
            seen.u, seen.v, _CONTEXT, photo.width, photo.height, _MIN_CROP
        )
        crop = photo.crop((left, top, right, bottom))
        mark = crop_box(seen.u, seen.v, _MARK, photo.width, photo.height)
        width = max(2, round(max(crop.size) / 150))
        ImageDraw.Draw(crop).rectangle(
            (mark[0] - left, mark[1] - top, mark[2] - left - 1, mark[3] - top - 1),
            outline=_MARK_COLOR,
            width=width,
        )
        scale = CROP_LONG_SIDE / max(crop.size)
        if scale < 1.0:
            crop = crop.resize(
                (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
            )
        buffer = io.BytesIO()
        crop.save(buffer, format="JPEG", quality=_JPEG_QUALITY)
        crops[seen.instance_id] = buffer.getvalue()
    return crops
