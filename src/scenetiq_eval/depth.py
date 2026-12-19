import math

import numpy as np
import numpy.typing as npt

MESH_DEPTH_TOLERANCE = 0.05


def rendered_depth(
    points: npt.ArrayLike,
    cam_to_world: npt.ArrayLike,
    intrinsics: npt.ArrayLike,
    width: int,
    height: int,
) -> np.ndarray:
    world = np.asarray(points, dtype=np.float64)
    w2c = np.linalg.inv(np.asarray(cam_to_world, dtype=np.float64))
    cam = world @ w2c[:3, :3].T + w2c[:3, 3]
    front = cam[:, 2] > 1e-3
    cam = cam[front]
    k = np.asarray(intrinsics, dtype=np.float64)
    u = np.floor(k[0, 0] * cam[:, 0] / cam[:, 2] + k[0, 2]).astype(np.int64)
    v = np.floor(k[1, 1] * cam[:, 1] / cam[:, 2] + k[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    flat = np.full(width * height, np.inf)
    np.minimum.at(flat, v[inside] * width + u[inside], cam[inside, 2])
    return flat.reshape(height, width)


def grow_nearest(rendered: np.ndarray) -> np.ndarray:
    padded = np.pad(rendered, 1, constant_values=np.inf)
    return np.minimum.reduce(
        [
            padded[1:-1, 1:-1],
            padded[:-2, 1:-1],
            padded[2:, 1:-1],
            padded[1:-1, :-2],
            padded[1:-1, 2:],
        ]
    )


def mesh_consistent_depth(
    depth: npt.ArrayLike,
    cam_to_world: npt.ArrayLike,
    intrinsics: npt.ArrayLike,
    points: npt.ArrayLike,
    tolerance: float = MESH_DEPTH_TOLERANCE,
) -> np.ndarray:
    measured = np.asarray(depth, dtype=np.float64)
    height, width = measured.shape
    rendered = grow_nearest(rendered_depth(points, cam_to_world, intrinsics, width, height))
    keep = (measured > 0) & (np.abs(measured - rendered) <= tolerance * measured)
    return np.where(keep, measured, 0.0)


def depth_errors(
    predicted: npt.ArrayLike, truth: npt.ArrayLike, scale: float
) -> tuple[float, float, int]:
    pred = np.asarray(predicted, dtype=np.float64) * scale
    true = np.asarray(truth, dtype=np.float64)
    both = (pred > 0) & (true > 0)
    if not both.any():
        return math.nan, math.nan, 0
    p, t = pred[both], true[both]
    abs_rel = float(np.mean(np.abs(p - t) / t))
    delta1 = float(np.mean(np.maximum(p / t, t / p) < 1.25))
    return abs_rel, delta1, int(both.sum())
