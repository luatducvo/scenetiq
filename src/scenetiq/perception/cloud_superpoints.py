import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray
from scenetiq.perception.superpoints import K_THRESH, MIN_VERTS
from scenetiq.reconstruction.point_cloud import (
    NORMAL_NEIGHBORS,
    estimate_normals,
    knn_indices,
    nearest_camera_direction,
)
from scenetiq.vendor.segmentator.segmentator import _segment_graph, _Universe

GRAPH_NEIGHBORS = 8


def _graph_edges(
    points: FloatArray, neighbors: npt.NDArray[np.int32], graph_neighbors: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    first = np.repeat(np.arange(len(points), dtype=np.int64), graph_neighbors)
    second = neighbors[:, :graph_neighbors].reshape(-1).astype(np.int64)
    low, high = np.minimum(first, second), np.maximum(first, second)
    keys = np.unique(low * len(points) + high)
    return keys // len(points), keys % len(points)


def cloud_superpoints(
    points: FloatArray,
    camera_centres: FloatArray,
    k_thresh: float = K_THRESH,
    min_verts: int = MIN_VERTS,
    graph_neighbors: int = GRAPH_NEIGHBORS,
    normal_neighbors: int = NORMAL_NEIGHBORS,
) -> npt.NDArray[np.int64]:
    count = len(points)
    neighbors = knn_indices(points, max(normal_neighbors, graph_neighbors))
    normals = estimate_normals(
        points, neighbors[:, :normal_neighbors], nearest_camera_direction(points, camera_centres)
    )
    edge_a, edge_b = _graph_edges(points, neighbors, min(graph_neighbors, neighbors.shape[1]))
    return segment_graph_ids(points, normals, edge_a, edge_b, k_thresh, min_verts, count)


def segment_graph_ids(
    points: FloatArray,
    normals: FloatArray,
    edge_a: npt.NDArray[np.int64],
    edge_b: npt.NDArray[np.int64],
    k_thresh: float,
    min_verts: int,
    count: int,
) -> npt.NDArray[np.int64]:
    direction = points[edge_b].astype(np.float64) - points[edge_a]
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = np.divide(direction, length, out=np.zeros_like(direction), where=length > 0)
    dot = np.einsum("ni,ni->n", normals[edge_a], normals[edge_b]).astype(np.float64)
    along = np.einsum("ni,ni->n", normals[edge_b], direction)
    weight = 1.0 - dot
    weight = np.where(along > 0, weight * weight, weight)
    universe, _ = _segment_graph(
        count, edge_a, edge_b, weight.astype(np.float32), np.float32(k_thresh)
    )
    roots = np.array([universe.find(i) for i in range(count)], dtype=np.int64)
    sizes = np.bincount(roots, minlength=count)
    small = (roots[edge_a] != roots[edge_b]) & (
        (sizes[roots[edge_a]] < min_verts) | (sizes[roots[edge_b]] < min_verts)
    )
    _join_small(universe, edge_a[small], edge_b[small], min_verts)
    final = np.array([universe.find(i) for i in range(count)], dtype=np.int64)
    _, ids = np.unique(final, return_inverse=True)
    return ids.reshape(-1)


def _join_small(
    universe: _Universe,
    edge_a: npt.NDArray[np.int64],
    edge_b: npt.NDArray[np.int64],
    min_verts: int,
) -> None:
    for a0, b0 in zip(edge_a.tolist(), edge_b.tolist(), strict=True):
        a = universe.find(a0)
        b = universe.find(b0)
        if a != b and (universe.size[a] < min_verts or universe.size[b] < min_verts):
            universe.join(a, b)
