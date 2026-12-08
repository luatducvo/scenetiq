from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.reconstruction.view_data import ViewData

MAX_MASKS_PER_VIEW = 255

_MODEL_ID = "facebook/sam2.1-hiera-large"
_POINTS_PER_SIDE = 48
_MASK_LONG_SIDE = 1024
_PRED_IOU_THRESH = 0.8
_STABILITY_SCORE_THRESH = 0.9
_MIN_AREA_FRACTION = 0.001


@dataclass
class ViewMasks:
    masks: npt.NDArray[np.uint8]
    scores: npt.NDArray[np.float32]


def select_masks(
    masks: npt.NDArray[np.bool_],
    scores: npt.ArrayLike,
    max_masks: int = MAX_MASKS_PER_VIEW,
    min_area: int = 0,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
    s = np.asarray(scores, dtype=np.float32)
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    candidates = np.flatnonzero(areas >= min_area)
    order = candidates[np.argsort(-s[candidates], kind="stable")][:max_masks]
    return masks[order].astype(np.uint8), s[order]


def mask_input_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    scale = long_side / max(width, height)
    if scale >= 1.0:
        return width, height
    return max(1, round(width * scale)), max(1, round(height * scale))


def downsample_masks(
    masks: npt.NDArray[np.bool_], width: int, height: int
) -> npt.NDArray[np.bool_]:
    if masks.shape[1:] == (height, width):
        return masks.astype(bool)
    out = np.zeros((len(masks), height, width), dtype=bool)
    for i, mask in enumerate(masks):
        small = Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (width, height), Image.Resampling.BOX
        )
        out[i] = np.asarray(small) >= 128
    return out


class SAM2Masker:
    def __init__(self) -> None:
        self._generator: Any = None

    def _load(self) -> Any:
        if self._generator is None:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2_hf

            model = build_sam2_hf(_MODEL_ID, device="cuda")
            self._generator = SAM2AutomaticMaskGenerator(
                model,
                points_per_side=_POINTS_PER_SIDE,
                pred_iou_thresh=_PRED_IOU_THRESH,
                stability_score_thresh=_STABILITY_SCORE_THRESH,
            )
        return self._generator

    def masks_for(
        self,
        view_data: ViewData,
        image_paths: Sequence[Path],
        checkpoint: Callable[[], None] | None = None,
    ) -> list[ViewMasks]:
        try:
            return self._generate(view_data, image_paths, checkpoint)
        finally:
            self._generator = None
            free_gpu_memory()

    def _generate(
        self,
        view_data: ViewData,
        image_paths: Sequence[Path],
        checkpoint: Callable[[], None] | None,
    ) -> list[ViewMasks]:
        import torch

        generator = self._load()
        _, height, width, _ = view_data.images.shape
        min_area = int(_MIN_AREA_FRACTION * height * width)
        result: list[ViewMasks] = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for path in image_paths:
                if checkpoint is not None:
                    checkpoint()
                with Image.open(path) as photo:
                    rgb = photo.convert("RGB")
                    rgb = rgb.resize(mask_input_size(*rgb.size, _MASK_LONG_SIDE))
                records = generator.generate(np.ascontiguousarray(np.asarray(rgb)))
                if not records:
                    result.append(
                        ViewMasks(
                            masks=np.zeros((0, height, width), dtype=np.uint8),
                            scores=np.zeros(0, dtype=np.float32),
                        )
                    )
                    continue
                masks = downsample_masks(
                    np.stack([r["segmentation"] for r in records]).astype(bool), width, height
                )
                scores = np.array([r["predicted_iou"] for r in records], dtype=np.float32)
                kept, kept_scores = select_masks(masks, scores, min_area=min_area)
                result.append(ViewMasks(masks=kept, scores=kept_scores))
        return result
