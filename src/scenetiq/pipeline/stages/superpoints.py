import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray
from scenetiq.vendor.segmentator.segmentator import segment

K_THRESH = 0.01
MIN_VERTS = 5


def mesh_superpoints(
    vertices: FloatArray,
    triangles: npt.ArrayLike,
    k_thresh: float = K_THRESH,
    min_verts: int = MIN_VERTS,
) -> npt.NDArray[np.int64]:
    return segment(vertices, triangles, kthr=k_thresh, seg_min_verts=min_verts)
