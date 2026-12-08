import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree

from scenetiq.domain.scene import FloatArray
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.view_data import ViewData

NORMAL_NEIGHBORS = 16

_KEY_BITS = 21
_KEY_OFFSET = 1 << (_KEY_BITS - 1)
_PENDING_ROWS = 4_000_000
_CHUNK = 200_000

_F64 = npt.NDArray[np.float64]
_Rows = tuple[npt.NDArray[np.int64], _F64, _F64, _F64]


def _voxel_keys(points: _F64, voxel: float) -> npt.NDArray[np.int64]:
    cells = np.floor(points / voxel).astype(np.int64) + _KEY_OFFSET
    return (cells[:, 0] << (2 * _KEY_BITS)) | (cells[:, 1] << _KEY_BITS) | cells[:, 2]


def _reduce(
    keys: npt.NDArray[np.int64],
    positions: _F64,
    colors: _F64,
    counts: _F64,
) -> _Rows:
    unique, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.reshape(-1)
    total = np.bincount(inverse, weights=counts, minlength=len(unique))
    merged_positions = np.empty((len(unique), 3))
    merged_colors = np.empty((len(unique), 3))
    for axis in range(3):
        merged_positions[:, axis] = np.bincount(
            inverse, weights=positions[:, axis] * counts, minlength=len(unique)
        )
        merged_colors[:, axis] = np.bincount(
            inverse, weights=colors[:, axis] * counts, minlength=len(unique)
        )
    return unique, merged_positions, merged_colors, total


def _view_pixels(
    depth: FloatArray, image: npt.NDArray[np.uint8], cam_to_world: FloatArray, k: FloatArray
) -> tuple[_F64, _F64]:
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    z = depth[v, u].astype(np.float64)
    x = (u - k[0, 2]) / k[0, 0] * z
    y = (v - k[1, 2]) / k[1, 1] * z
    cam = np.stack([x, y, z], axis=1)
    world = cam @ cam_to_world[:3, :3].astype(np.float64).T + cam_to_world[:3, 3]
    return world, image[v, u].astype(np.float64)


def depth_point_cloud(views: ViewData, voxel: float) -> SceneGeometry:
    pending: list[_Rows] = []
    rows = 0
    for depth, image, camera in zip(views.depth, views.images, views.cameras, strict=True):
        world, colors = _view_pixels(
            np.asarray(depth, dtype=np.float32),
            np.asarray(image, dtype=np.uint8),
            camera.cam_to_world,
            camera.intrinsics,
        )
        if not len(world):
            continue
        pending.append(
            _reduce(_voxel_keys(world, voxel), world, colors, np.ones(len(world), np.float64))
        )
        rows += len(pending[-1][0])
        if rows > _PENDING_ROWS and len(pending) > 1:
            pending = [_merge(pending)]
            rows = len(pending[0][0])
    if not pending:
        raise RuntimeError("no View has valid depth; cannot build a point cloud")
    _, positions, colors, counts = _merge(pending)
    points = (positions / counts[:, None]).astype(np.float32)
    mean_colors = np.clip(np.rint(colors / counts[:, None]), 0, 255).astype(np.uint8)
    return SceneGeometry(
        points=points,
        colors=mean_colors,
        triangles=np.zeros((0, 3), dtype=np.int32),
        views=views,
        point_spacing=voxel,
        gravity_aligned=False,
    )


def _merge(
    pending: list[_Rows],
) -> _Rows:
    keys = np.concatenate([p[0] for p in pending])
    counts = np.concatenate([p[3] for p in pending])
    positions = np.concatenate([p[1] for p in pending]) / counts[:, None]
    colors = np.concatenate([p[2] for p in pending]) / counts[:, None]
    return _reduce(keys, positions, colors, counts)


def knn_indices(points: FloatArray, neighbors: int) -> npt.NDArray[np.int32]:
    tree = KDTree(points)
    count = min(neighbors + 1, len(points))
    out = np.empty((len(points), count - 1), dtype=np.int32)
    for start in range(0, len(points), _CHUNK):
        chunk = points[start : start + _CHUNK]
        _, index = tree.query(chunk, k=count, workers=-1)
        out[start : start + _CHUNK] = np.asarray(index).reshape(len(chunk), count)[:, 1:]
    return out


def estimate_normals(
    points: FloatArray, neighbors: npt.NDArray[np.int32], toward: FloatArray
) -> FloatArray:
    normals = np.zeros((len(points), 3), dtype=np.float32)
    for start in range(0, len(points), _CHUNK):
        stop = start + _CHUNK
        local = points[neighbors[start:stop]].astype(np.float64)
        local = np.concatenate([local, points[start:stop, None, :].astype(np.float64)], axis=1)
        local -= local.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", local, local)
        _, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, :, 0]
        flip = np.einsum("ni,ni->n", normal, toward[start:stop]) < 0
        normal[flip] *= -1.0
        normals[start:stop] = normal
    return normals


def nearest_camera_direction(points: FloatArray, camera_centres: FloatArray) -> FloatArray:
    _, nearest = KDTree(camera_centres).query(points, workers=-1)
    return (camera_centres[nearest] - points).astype(np.float32)
