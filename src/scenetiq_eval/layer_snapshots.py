from typing import Any

import numpy as np

from scenetiq.domain.camera import Camera
from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import ViewData


def pack_masks(view_masks: list[ViewMasks], height: int, width: int) -> dict[str, Any]:
    stacked = [vm.masks.reshape(len(vm.masks), height * width).astype(bool) for vm in view_masks]
    flat = np.concatenate(stacked) if stacked else np.zeros((0, height * width), dtype=bool)
    scores = [vm.scores for vm in view_masks]
    return {
        "mask_counts": np.asarray([len(vm.masks) for vm in view_masks], dtype=np.int64),
        "mask_scores": np.concatenate(scores).astype(np.float32) if scores else np.zeros(0),
        "mask_bits": np.packbits(flat, axis=1),
    }


def unpack_masks(arrays: dict[str, np.ndarray], height: int, width: int) -> list[ViewMasks]:
    flat = np.unpackbits(arrays["mask_bits"], axis=1, count=height * width).astype(np.uint8)
    bounds = np.concatenate([[0], np.cumsum(arrays["mask_counts"])])
    scores = np.asarray(arrays["mask_scores"], dtype=np.float32)
    return [
        ViewMasks(
            flat[bounds[i] : bounds[i + 1]].reshape(-1, height, width),
            scores[bounds[i] : bounds[i + 1]],
        )
        for i in range(len(bounds) - 1)
    ]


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
