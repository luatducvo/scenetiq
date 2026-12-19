from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass
class InstanceMap:
    instance_ids: np.ndarray
    confidences: dict[int, float] = field(default_factory=dict)


@dataclass
class ViewMasks:
    masks: npt.NDArray[np.uint8]
    scores: npt.NDArray[np.float32]
