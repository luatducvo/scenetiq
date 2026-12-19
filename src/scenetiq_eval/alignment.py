from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Float64Array = npt.NDArray[np.float64]

_ICP_ITERATIONS = 30
_ICP_TOLERANCE = 1e-5


@dataclass(frozen=True)
class Similarity:
    scale: float
    rotation: Float64Array
    translation: Float64Array

    @classmethod
    def identity(cls) -> Similarity:
        return cls(1.0, np.eye(3), np.zeros(3))

    def apply(self, points: npt.ArrayLike) -> Float64Array:
        p = np.asarray(points, dtype=np.float64)
        return self.scale * p @ self.rotation.T + self.translation

    def inverse(self) -> Similarity:
        rotation = self.rotation.T
        return Similarity(1.0 / self.scale, rotation, -(rotation @ self.translation) / self.scale)

    def then(self, other: Similarity) -> Similarity:
        return Similarity(
            scale=other.scale * self.scale,
            rotation=other.rotation @ self.rotation,
            translation=other.scale * other.rotation @ self.translation + other.translation,
        )


def umeyama(source: npt.ArrayLike, target: npt.ArrayLike, with_scale: bool = True) -> Similarity:
    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(target, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or src.shape != dst.shape:
        raise ValueError(f"need two (N, 3) arrays of one shape, got {src.shape} and {dst.shape}")
    if len(src) < 3:
        raise ValueError(f"need at least 3 point pairs, got {len(src)}")
    mean_src, mean_dst = src.mean(axis=0), dst.mean(axis=0)
    centred_src, centred_dst = src - mean_src, dst - mean_dst
    covariance = centred_dst.T @ centred_src / len(src)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    variance = float((centred_src**2).sum() / len(src))
    if variance <= 1e-12:
        raise ValueError("the source points are all at one place")
    scale = float(np.trace(np.diag(singular) @ sign) / variance) if with_scale else 1.0
    return Similarity(scale, rotation, mean_dst - scale * rotation @ mean_src)


def trajectory_error(estimated: npt.ArrayLike, reference: npt.ArrayLike) -> float:
    diff = np.asarray(estimated, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    return float(np.sqrt((diff**2).sum(axis=1).mean()))


def refine_icp(
    source: npt.ArrayLike,
    target: npt.ArrayLike,
    initial: Similarity,
    max_distance: float,
) -> Similarity:
    from scipy.spatial import KDTree

    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(target, dtype=np.float64)
    tree = KDTree(dst)
    current = initial
    for _ in range(_ICP_ITERATIONS):
        moved = current.apply(src)
        distance, index = tree.query(moved, distance_upper_bound=max_distance)
        keep = np.isfinite(distance)
        if keep.sum() < 3:
            break
        step = umeyama(moved[keep], dst[index[keep]], with_scale=False)
        current = current.then(step)
        angle = np.arccos(np.clip((np.trace(step.rotation) - 1.0) / 2.0, -1.0, 1.0))
        if angle < _ICP_TOLERANCE and np.linalg.norm(step.translation) < _ICP_TOLERANCE:
            break
    return current
