from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray


@dataclass(frozen=True)
class Camera:
    cam_to_world: FloatArray
    intrinsics: FloatArray
    width: int
    height: int


@dataclass(frozen=True)
class Viewer:
    position: tuple[float, float, float]
    forward: tuple[float, float, float]


def camera_viewer(cam_to_world: FloatArray) -> Viewer:
    pose = np.asarray(cam_to_world, dtype=np.float64)
    p, f = pose[:3, 3], pose[:3, 2]
    return Viewer((float(p[0]), float(p[1]), float(p[2])), (float(f[0]), float(f[1]), float(f[2])))


def w2c_to_c2w(w2c: npt.ArrayLike) -> FloatArray:
    m = np.asarray(w2c, dtype=np.float64)
    rot, trans = m[:3, :3], m[:3, 3]
    out = np.eye(4)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ trans
    return out.astype(np.float32)


def c2w_to_w2c(c2w: npt.ArrayLike) -> FloatArray:
    return w2c_to_c2w(c2w)


def project_visible(
    points: FloatArray, camera: Camera, depth: FloatArray, rtol: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], FloatArray]:
    w2c = c2w_to_w2c(camera.cam_to_world)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    front = z > 1e-6
    k = camera.intrinsics
    safe_z = np.where(front, z, 1.0)
    u = np.round(k[0, 0] * cam[:, 0] / safe_z + k[0, 2]).astype(np.int64)
    v = np.round(k[1, 1] * cam[:, 1] / safe_z + k[1, 2]).astype(np.int64)
    inside = front & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    index = np.flatnonzero(inside)
    u, v, z = u[index], v[index], z[index]
    seen = depth[v, u]
    ok = (seen > 0) & (np.abs(z - seen) <= rtol * seen)
    return index[ok], u[ok], v[ok], z[ok]


def visible_pixels(
    points: FloatArray, camera: Camera, depth: FloatArray, rtol: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], FloatArray]:
    _, u, v, z = project_visible(points, camera, depth, rtol)
    return u, v, z
