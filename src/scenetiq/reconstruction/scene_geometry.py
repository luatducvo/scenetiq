from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.domain.scene import FloatArray
from scenetiq.reconstruction.view_data import ViewData


@dataclass
class SceneGeometry:
    points: FloatArray
    colors: npt.NDArray[np.uint8]
    triangles: npt.NDArray[np.int32]
    views: ViewData
    point_spacing: float
    gravity_aligned: bool
