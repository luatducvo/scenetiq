import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray


def w2c_to_c2w(w2c: npt.ArrayLike) -> FloatArray:
    m = np.asarray(w2c, dtype=np.float64)
    rot, trans = m[:3, :3], m[:3, 3]
    out = np.eye(4)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ trans
    return out.astype(np.float32)


def c2w_to_w2c(c2w: npt.ArrayLike) -> FloatArray:
    return w2c_to_c2w(c2w)
