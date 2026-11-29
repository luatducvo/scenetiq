import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray
from scenetiq.vendor.segmentator.segmentator import segment

_K_THRESH = 0.01
_MIN_VERTS = 20


def mesh_superpoints(vertices: FloatArray, triangles: npt.ArrayLike) -> npt.NDArray[np.int64]:
    return segment(vertices, triangles, kthr=_K_THRESH, seg_min_verts=_MIN_VERTS)
