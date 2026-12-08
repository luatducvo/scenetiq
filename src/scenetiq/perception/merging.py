from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray
from scenetiq.perception.masking import ViewMasks
from scenetiq.reconstruction.view_data import ViewData

MIN_MERGE_POINTS = 8

MIN_MERGE_PRIMITIVES = 2


@dataclass(frozen=True)
class MergeSettings:
    visibility_rtol: float = 0.05
    merge_small_points: int = 200
    min_instance_points: int = 50
    split_radius: float | None = None


def labels_to_instance_ids(labels: npt.ArrayLike, min_points: int) -> npt.NDArray[np.int32]:
    lab = np.asarray(labels)
    out = np.full(lab.shape, -1, dtype=np.int32)
    values, counts = np.unique(lab[lab != 0], return_counts=True)
    keep = counts >= min_points
    values, counts = values[keep], counts[keep]
    for new_id, value in enumerate(values[np.argsort(-counts, kind="stable")]):
        out[lab == value] = new_id
    return out


def split_disconnected(
    points: FloatArray, instance_ids: npt.ArrayLike, radius: float, min_points: int
) -> npt.NDArray[np.int32]:
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    ids = np.asarray(instance_ids)
    out = np.zeros(len(ids), dtype=np.int64)
    next_label = 1
    for iid in np.unique(ids[ids >= 0]):
        member = np.flatnonzero(ids == iid)
        graph = KDTree(points[member]).sparse_distance_matrix(
            KDTree(points[member]), radius, output_type="coo_matrix"
        )
        _, parts = connected_components(graph, directed=False)
        out[member] = parts + next_label
        next_label += int(parts.max()) + 1
    return labels_to_instance_ids(out, min_points)


def merge_instances(
    points: FloatArray,
    primitive_ids: npt.ArrayLike,
    view_data: ViewData,
    view_masks: list[ViewMasks],
    settings: MergeSettings | None = None,
) -> npt.NDArray[np.int32]:
    settings = settings or MergeSettings()
    point_count = len(points)
    if point_count < MIN_MERGE_POINTS:
        raise RuntimeError(
            f"the fused Scene has only {point_count} points, too few to form Instances "
            f"(at least {MIN_MERGE_POINTS} are needed); check the depth and Fusing stages"
        )
    primitive_count = len(np.unique(np.asarray(primitive_ids)))
    if primitive_count < MIN_MERGE_PRIMITIVES:
        raise RuntimeError(
            f"the fused Scene has only {primitive_count} primitive in {point_count} points, "
            f"too few to form Instances (at least {MIN_MERGE_PRIMITIVES} are needed)"
        )

    from scenetiq.vendor.mv3dis.in_memory import InMemoryMV3DIS

    used = [i for i, vm in enumerate(view_masks) if len(vm.masks) > 0]
    if not used:
        raise RuntimeError("no View produced any Mask; nothing to merge into Instances")
    agent = InMemoryMV3DIS(
        points=np.asarray(points, dtype=np.float32),
        seg_ids=np.asarray(primitive_ids),
        poses=np.stack([view_data.cameras[i].cam_to_world for i in used]).astype(np.float32),
        intrinsics=np.stack([view_data.cameras[i].intrinsics for i in used]).astype(np.float32),
        depths=view_data.depth[used],
        mask_list=[view_masks[i].masks for i in used],
        pred_score=[view_masks[i].scores for i in used],
        thres_dis=settings.visibility_rtol,
        thres_merge=settings.merge_small_points,
    )
    instance_ids = labels_to_instance_ids(agent.run(), settings.min_instance_points)
    if settings.split_radius is None:
        return instance_ids
    return split_disconnected(
        points, instance_ids, settings.split_radius, settings.min_instance_points
    )
