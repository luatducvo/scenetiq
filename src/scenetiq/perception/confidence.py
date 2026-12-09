import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray
from scenetiq.perception.masking import ViewMasks
from scenetiq.reconstruction.cameras import project_visible
from scenetiq.reconstruction.view_data import ViewData

_VISIBILITY_RTOL = 0.05
_MIN_VISIBLE_POINTS = 20


def instance_confidence(
    points: FloatArray,
    instance_ids: npt.ArrayLike,
    view_data: ViewData,
    view_masks: list[ViewMasks],
    rtol: float = _VISIBILITY_RTOL,
    min_visible: int = _MIN_VISIBLE_POINTS,
) -> dict[int, float]:
    ids = np.asarray(instance_ids)
    known = np.unique(ids[ids >= 0])
    if not len(known):
        return {}
    column = np.full(int(known.max()) + 1, -1, dtype=np.int64)
    column[known] = np.arange(len(known))
    totals = np.zeros(len(known))
    views = np.zeros(len(known))
    for camera, depth, masks in zip(view_data.cameras, view_data.depth, view_masks, strict=True):
        if not len(masks.masks):
            continue
        index, u, v, _ = project_visible(points, camera, np.asarray(depth, np.float32), rtol)
        labels = ids[index]
        labelled = labels >= 0
        cols = column[labels[labelled]]
        visible = np.bincount(cols, minlength=len(known))
        best = np.zeros(len(known))
        if len(masks.masks):
            inside = masks.masks[:, v, u].astype(bool)
            for k, score in enumerate(masks.scores):
                hits = inside[k]
                size = int(hits.sum())
                if size == 0:
                    continue
                counts = np.bincount(cols[hits[labelled]], minlength=len(known))
                coverage = counts / np.maximum(visible, 1)
                purity = counts / size
                best = np.maximum(best, coverage * purity * float(score))
        seen = visible >= min_visible
        totals[seen] += best[seen]
        views[seen] += 1
    confidence = np.where(views > 0, totals / np.maximum(views, 1), 0.0)
    return {int(i): float(c) for i, c in zip(known, confidence, strict=True)}
