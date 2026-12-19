from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import ViewData
from scenetiq.infrastructure.models.gpu_memory import free_gpu_memory

MAX_MASKS_PER_VIEW = 255

_MODEL_ID = "facebook/sam2.1-hiera-large"
_POINTS_PER_SIDE = 48
_MASK_LONG_SIDE = 1024
_PRED_IOU_THRESH = 0.8
_STABILITY_SCORE_THRESH = 0.9
_MIN_AREA_FRACTION = 0.001
_FINISHING_VIEWS = 2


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


def segment_photos[P, R, M](
    paths: Sequence[Path],
    load: Callable[[Path], P],
    segment: Callable[[P], R],
    finish: Callable[[R], M],
    checkpoint: Callable[[], None] | None = None,
) -> list[M]:
    finished: list[Future[M]] = []
    with ThreadPoolExecutor(1) as loader, ThreadPoolExecutor(_FINISHING_VIEWS) as finisher:
        upcoming = loader.submit(load, paths[0]) if paths else None
        for number in range(len(paths)):
            if checkpoint is not None:
                checkpoint()
            assert upcoming is not None
            photo = upcoming.result()
            if number + 1 < len(paths):
                upcoming = loader.submit(load, paths[number + 1])
            if number >= _FINISHING_VIEWS:
                finished[number - _FINISHING_VIEWS].result()
            finished.append(finisher.submit(finish, segment(photo)))
        return [future.result() for future in finished]


def load_photo(path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as photo:
        rgb = photo.convert("RGB")
    rgb = rgb.resize(mask_input_size(*rgb.size, _MASK_LONG_SIDE))
    return np.ascontiguousarray(np.asarray(rgb))


def view_masks(records: list[dict[str, Any]], width: int, height: int) -> ViewMasks:
    if not records:
        return ViewMasks(
            masks=np.zeros((0, height, width), dtype=np.uint8),
            scores=np.zeros(0, dtype=np.float32),
        )
    masks = downsample_masks(
        np.stack([r["segmentation"] for r in records]).astype(bool), width, height
    )
    scores = np.array([r["predicted_iou"] for r in records], dtype=np.float32)
    kept, kept_scores = select_masks(
        masks, scores, min_area=int(_MIN_AREA_FRACTION * height * width)
    )
    return ViewMasks(masks=kept, scores=kept_scores)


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
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            return segment_photos(
                image_paths,
                load_photo,
                generator.generate,
                lambda records: view_masks(records, width, height),
                checkpoint,
            )
