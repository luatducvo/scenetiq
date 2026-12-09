from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from scenetiq.domain.scene import FloatArray
from scenetiq.perception.masking import ViewMasks
from scenetiq.reconstruction.cameras import project_visible
from scenetiq.reconstruction.view_data import ViewData

_VISIBILITY_RTOL = 0.05
_SAMPLE_POINTS = 50_000
_WANTED_OBSERVERS = 2


class ViewMasker(Protocol):
    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]: ...


def covering_views(
    points: FloatArray,
    view_data: ViewData,
    count: int,
    rtol: float = _VISIBILITY_RTOL,
    sample: int = _SAMPLE_POINTS,
    wanted: int = _WANTED_OBSERVERS,
) -> list[int]:
    total = len(view_data)
    if count >= total:
        return list(range(total))
    chosen_points = np.asarray(points, dtype=np.float32)
    if len(chosen_points) > sample:
        pick = np.random.default_rng(0).choice(len(chosen_points), sample, replace=False)
        chosen_points = chosen_points[np.sort(pick)]
    seen = np.zeros((total, len(chosen_points)), dtype=bool)
    for i, camera in enumerate(view_data.cameras):
        depth = np.asarray(view_data.depth[i], dtype=np.float32)
        index, _, _, _ = project_visible(chosen_points, camera, depth, rtol)
        seen[i, index] = True
    observers = np.zeros(len(chosen_points), dtype=np.int64)
    chosen: list[int] = []
    left = np.ones(total, dtype=bool)
    for _ in range(max(count, 0)):
        useful = (observers < wanted)[None, :] & seen
        gain = np.where(left, useful.sum(axis=1), -1)
        best = int(np.argmax(gain))
        chosen.append(best)
        left[best] = False
        observers += seen[best]
    return sorted(chosen)


def subset_views(view_data: ViewData, chosen: Sequence[int]) -> ViewData:
    index = list(chosen)
    return ViewData(
        images=view_data.images[index],
        depth=view_data.depth[index],
        cameras=[view_data.cameras[i] for i in index],
    )


def masks_for_views(
    masker: ViewMasker,
    points: FloatArray,
    view_data: ViewData,
    image_paths: Sequence[Path],
    checkpoint: Callable[[], None],
    count: int | None,
) -> list[ViewMasks]:
    if count is None or count >= len(view_data):
        return masker.masks_for(view_data, image_paths, checkpoint)
    chosen = covering_views(points, view_data, count)
    found = masker.masks_for(
        subset_views(view_data, chosen), [image_paths[i] for i in chosen], checkpoint
    )
    _, height, width = view_data.depth.shape
    empty = ViewMasks(
        masks=np.zeros((0, height, width), dtype=np.uint8), scores=np.zeros(0, dtype=np.float32)
    )
    by_view = dict(zip(chosen, found, strict=True))
    return [by_view.get(i, empty) for i in range(len(view_data))]
