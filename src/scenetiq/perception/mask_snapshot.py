from typing import Any

import numpy as np

from scenetiq.domain.instance_map import ViewMasks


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
