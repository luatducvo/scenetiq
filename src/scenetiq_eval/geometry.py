from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class SurfaceScores:
    accuracy: float
    completeness: float
    precision: float
    recall: float

    @property
    def chamfer(self) -> float:
        return (self.accuracy + self.completeness) / 2

    @property
    def fscore(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total > 0 else 0.0


def subsample(points: npt.ArrayLike, limit: int, seed: int = 0) -> npt.NDArray[np.float64]:
    p = np.asarray(points, dtype=np.float64)
    if len(p) <= limit:
        return p
    rng = np.random.default_rng(seed)
    return p[rng.choice(len(p), size=limit, replace=False)]


def surface_scores(
    predicted: npt.ArrayLike, reference: npt.ArrayLike, threshold: float
) -> SurfaceScores:
    from scipy.spatial import KDTree

    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if len(pred) == 0 or len(ref) == 0:
        raise ValueError("both point sets need at least one point")
    to_ref, _ = KDTree(ref).query(pred, workers=-1)
    to_pred, _ = KDTree(pred).query(ref, workers=-1)
    return SurfaceScores(
        accuracy=float(np.mean(to_ref)),
        completeness=float(np.mean(to_pred)),
        precision=float(np.mean(to_ref <= threshold)),
        recall=float(np.mean(to_pred <= threshold)),
    )
