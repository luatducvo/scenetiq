from dataclasses import dataclass, field

import numpy as np


@dataclass
class InstanceMap:
    instance_ids: np.ndarray
    confidences: dict[int, float] = field(default_factory=dict)
