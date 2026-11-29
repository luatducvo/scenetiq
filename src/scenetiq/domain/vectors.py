import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray


def l2_normalize(vector: npt.ArrayLike) -> FloatArray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr if norm == 0.0 else (arr / norm).astype(np.float32)
