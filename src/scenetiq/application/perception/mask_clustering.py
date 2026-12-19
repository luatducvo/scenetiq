from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

from scenetiq.application.perception.instance_confidence import instance_confidence
from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import project_visible
from scenetiq.domain.instance_map import InstanceMap, ViewMasks
from scenetiq.domain.scene_geometry import ViewData

_THREADS = 4

_Membership = tuple[sparse.csr_matrix, npt.NDArray[np.float32]]


@dataclass(frozen=True)
class ClusterSettings:
    visibility_rtol: float = 0.05
    seen_fraction: float = 0.3
    contain_fraction: float = 0.3
    consensus: float = 0.3
    min_observers: int = 2
    min_mask_points: int = 20
    min_cluster_masks: int = 2
    min_votes: int = 1
    min_instance_points: int = 50
    stride: int = 1


def labels_to_instance_ids(labels: npt.ArrayLike, min_points: int) -> npt.NDArray[np.int32]:
    lab = np.asarray(labels)
    out = np.full(lab.shape, -1, dtype=np.int32)
    values, counts = np.unique(lab[lab != 0], return_counts=True)
    keep = counts >= min_points
    values, counts = values[keep], counts[keep]
    for new_id, value in enumerate(values[np.argsort(-counts, kind="stable")]):
        out[lab == value] = new_id
    return out


def _membership(
    points: FloatArray, view_data: ViewData, view: int, masks: ViewMasks, rtol: float
) -> _Membership:
    count = len(points)
    camera = view_data.cameras[view]
    depth = np.asarray(view_data.depth[view], dtype=np.float32)
    index, u, v, _ = project_visible(points, camera, depth, rtol)
    visible = np.zeros(count, dtype=np.float32)
    visible[index] = 1.0
    inside = masks.masks[:, v, u].astype(bool)
    mask_index, point_index = np.nonzero(inside)
    data = np.ones(len(mask_index), dtype=np.float32)
    matrix = sparse.csr_matrix(
        (data, (index[point_index], mask_index)), shape=(count, len(masks.masks))
    )
    return matrix, visible


def _memberships(
    points: FloatArray,
    view_data: ViewData,
    used: list[int],
    view_masks: list[ViewMasks],
    rtol: float,
) -> list[_Membership]:
    with ThreadPoolExecutor(_THREADS) as executor:
        return list(
            executor.map(
                lambda view: _membership(points, view_data, view, view_masks[view], rtol), used
            )
        )


class _Clusters:
    def __init__(self, count: int, view_of: npt.NDArray[np.int64]) -> None:
        self.parent = list(range(count))
        self.views = [1 << int(view) for view in view_of]
        self.members = [1] * count

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b or self.views[a] & self.views[b]:
            return
        self.parent[b] = a
        self.views[a] |= self.views[b]
        self.members[a] += self.members[b]


def _consensus_edges(
    pieces: list[_Membership],
    used: list[int],
    view_masks: list[ViewMasks],
    settings: ClusterSettings,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    point_masks = sparse.hstack([p[0] for p in pieces], format="csr")
    by_mask = point_masks.T.tocsr()
    total = by_mask.shape[0]
    size = np.asarray(by_mask.sum(axis=1)).ravel()
    view_of = np.concatenate(
        [np.full(len(view_masks[i].masks), n, dtype=np.int64) for n, i in enumerate(used)]
    )
    valid = size >= settings.min_mask_points
    seen = np.zeros((total, len(used)), dtype=bool)
    shared = sparse.csr_matrix((total, total), dtype=np.float32)
    offset = 0
    for n, (matrix, visible) in enumerate(pieces):
        width = matrix.shape[1]
        counts = (by_mask @ matrix).tocoo()
        seen_here = np.asarray(by_mask @ visible).ravel()
        seen[:, n] = valid & (seen_here > 0) & (seen_here >= settings.seen_fraction * size)
        keep = seen[counts.row, n] & (
            counts.data >= settings.contain_fraction * seen_here[counts.row]
        )
        contained = sparse.csr_matrix(
            (np.ones(int(keep.sum()), dtype=np.float32), (counts.row[keep], counts.col[keep])),
            shape=(total, width),
        )
        pair = contained @ contained.T
        pair.data[:] = 1.0
        shared = shared + pair
        offset += width
    upper = sparse.triu(shared, k=1).tocoo()
    row, col, supporters = upper.row.astype(np.int64), upper.col.astype(np.int64), upper.data
    different = view_of[row] != view_of[col]
    row, col, supporters = row[different], col[different], supporters[different]
    observers = np.zeros(len(row), dtype=np.int64)
    for start in range(0, len(row), 1_000_000):
        stop = start + 1_000_000
        observers[start:stop] = (seen[row[start:stop]] & seen[col[start:stop]]).sum(axis=1)
    rate = supporters / np.maximum(observers, 1)
    keep = (observers >= settings.min_observers) & (rate >= settings.consensus)
    return row[keep], col[keep], rate[keep]


def _cluster_masks(
    total: int,
    view_of: npt.NDArray[np.int64],
    row: npt.NDArray[np.int64],
    col: npt.NDArray[np.int64],
    rate: npt.NDArray[np.float64],
    min_members: int,
) -> npt.NDArray[np.int64]:
    clusters = _Clusters(total, view_of)
    for k in np.argsort(-rate, kind="stable").tolist():
        clusters.join(int(row[k]), int(col[k]))
    roots = np.array([clusters.find(i) for i in range(total)], dtype=np.int64)
    sizes = np.bincount(roots, minlength=total)
    label = np.full(total, -1, dtype=np.int64)
    eligible = np.flatnonzero((roots == np.arange(total)) & (sizes >= min_members))
    label[eligible] = np.arange(len(eligible))
    return np.where(sizes[roots] >= min_members, label[roots], -1)


def cluster_masks(
    points: FloatArray,
    view_data: ViewData,
    view_masks: list[ViewMasks],
    settings: ClusterSettings | None = None,
) -> InstanceMap:
    settings = settings or ClusterSettings()
    used = [i for i, vm in enumerate(view_masks) if len(vm.masks) > 0]
    if not used:
        raise RuntimeError("no View produced any Mask; nothing to cluster into Instances")
    rtol = settings.visibility_rtol
    stride = max(1, settings.stride)
    sampled = _memberships(points[::stride], view_data, used, view_masks, rtol)
    row, col, rate = _consensus_edges(sampled, used, view_masks, settings)
    view_of = np.concatenate(
        [np.full(len(view_masks[i].masks), n, dtype=np.int64) for n, i in enumerate(used)]
    )
    mask_cluster = _cluster_masks(len(view_of), view_of, row, col, rate, settings.min_cluster_masks)
    clusters = int(mask_cluster.max()) + 1
    ids = np.full(len(points), -1, dtype=np.int32)
    if clusters > 0:
        votes = sparse.csr_matrix((len(points), clusters), dtype=np.float32)
        offset = 0
        full = sampled if stride == 1 else _memberships(points, view_data, used, view_masks, rtol)
        for matrix, _ in full:
            width = matrix.shape[1]
            assigned = mask_cluster[offset : offset + width]
            offset += width
            have = np.flatnonzero(assigned >= 0)
            if not len(have):
                continue
            onehot = sparse.csr_matrix(
                (np.ones(len(have), np.float32), (have, assigned[have])), shape=(width, clusters)
            )
            seen = matrix @ onehot
            seen.data[:] = 1.0
            votes = votes + seen
        best = np.asarray(votes.max(axis=1).todense()).ravel()
        winner = np.asarray(votes.argmax(axis=1)).ravel()
        labels = np.where(best >= settings.min_votes, winner + 1, 0)
        ids = labels_to_instance_ids(labels, settings.min_instance_points)
    return InstanceMap(ids, instance_confidence(points, ids, view_data, view_masks))
