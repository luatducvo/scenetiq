from typing import Any

import numpy as np

from scenetiq.domain.scene import Camera
from scenetiq.pipeline.stages.masking import ViewMasks
from scenetiq.pipeline.view_data import ViewData


def pack_segmentation(view_data: ViewData, view_masks: list[ViewMasks]) -> dict[str, Any]:
    _, height, width = view_data.depth.shape
    stacked = [vm.masks.reshape(len(vm.masks), height * width).astype(bool) for vm in view_masks]
    flat = np.concatenate(stacked) if stacked else np.zeros((0, height * width), dtype=bool)
    return {
        "depth": view_data.depth.astype(np.float16),
        "cam_to_world": np.stack([c.cam_to_world for c in view_data.cameras]).astype(np.float32),
        "intrinsics": np.stack([c.intrinsics for c in view_data.cameras]).astype(np.float32),
        "mask_counts": np.asarray([len(vm.masks) for vm in view_masks], dtype=np.int64),
        "mask_scores": np.concatenate([vm.scores for vm in view_masks]).astype(np.float32),
        "mask_bits": np.packbits(flat, axis=1),
    }


def unpack_segmentation(arrays: dict[str, np.ndarray]) -> tuple[ViewData, list[ViewMasks]]:
    depth = np.asarray(arrays["depth"], dtype=np.float32)
    views, height, width = depth.shape
    cameras = [
        Camera(
            cam_to_world=np.asarray(arrays["cam_to_world"][i], np.float32),
            intrinsics=np.asarray(arrays["intrinsics"][i], np.float32),
            width=width,
            height=height,
        )
        for i in range(views)
    ]
    flat = np.unpackbits(arrays["mask_bits"], axis=1, count=height * width).astype(np.uint8)
    bounds = np.concatenate([[0], np.cumsum(arrays["mask_counts"])])
    scores = np.asarray(arrays["mask_scores"], dtype=np.float32)
    masks = [
        ViewMasks(
            flat[bounds[i] : bounds[i + 1]].reshape(-1, height, width),
            scores[bounds[i] : bounds[i + 1]],
        )
        for i in range(views)
    ]
    images = np.zeros((views, height, width, 3), dtype=np.uint8)
    return ViewData(images=images, depth=depth, cameras=cameras), masks
