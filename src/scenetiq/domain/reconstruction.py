from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Camera
from scenetiq.domain.instance import Instance


@dataclass
class Reconstruction:
    points: FloatArray
    colors: npt.NDArray[np.uint8]
    instance_ids: npt.NDArray[np.int32]
    cameras: list[Camera] = field(default_factory=list)
    instances: list[Instance] = field(default_factory=list)
    crops: dict[int, bytes] = field(default_factory=dict)
