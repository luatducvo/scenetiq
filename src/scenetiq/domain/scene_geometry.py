from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Camera


@dataclass
class ViewData:
    images: npt.NDArray[np.uint8]
    depth: FloatArray
    cameras: list[Camera]

    def __len__(self) -> int:
        return len(self.cameras)


@dataclass
class FusedGeometry:
    vertices: FloatArray
    colors: npt.NDArray[np.uint8]
    triangles: npt.NDArray[np.int32]


@dataclass
class SceneGeometry:
    points: FloatArray
    colors: npt.NDArray[np.uint8]
    triangles: npt.NDArray[np.int32]
    views: ViewData
    point_spacing: float
    gravity_aligned: bool
