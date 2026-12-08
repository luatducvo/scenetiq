from typing import Any

import numpy as np

from scenetiq.domain.scene import Camera
from scenetiq.reconstruction.view_data import ViewData


def pack_views(views: ViewData) -> dict[str, Any]:
    return {
        "depth": views.depth.astype(np.float16),
        "cam_to_world": np.stack([c.cam_to_world for c in views.cameras]).astype(np.float32),
        "intrinsics": np.stack([c.intrinsics for c in views.cameras]).astype(np.float32),
    }


def unpack_views(arrays: dict[str, np.ndarray]) -> ViewData:
    depth = np.asarray(arrays["depth"], dtype=np.float32)
    count, height, width = depth.shape
    cameras = [
        Camera(
            cam_to_world=np.asarray(arrays["cam_to_world"][i], np.float32),
            intrinsics=np.asarray(arrays["intrinsics"][i], np.float32),
            width=width,
            height=height,
        )
        for i in range(count)
    ]
    images = np.zeros((count, height, width, 3), dtype=np.uint8)
    return ViewData(images=images, depth=depth, cameras=cameras)
