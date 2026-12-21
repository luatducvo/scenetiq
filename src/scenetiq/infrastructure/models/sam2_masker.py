import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from loguru import logger
from PIL import Image

from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import ViewData
from scenetiq.infrastructure.models.gpu_memory import free_gpu_memory

MAX_MASKS_PER_VIEW = 255

_MODEL_ID = "facebook/sam2.1-hiera-large"
_POINTS_PER_SIDE = 48
_POINTS_PER_BATCH = 256
_MIN_POINTS_PER_BATCH = 16
_MASKS_PER_RESIZE = 128
_MASK_LONG_SIDE = 1024
_PRED_IOU_THRESH = 0.8
_STABILITY_SCORE_THRESH = 0.9
_STABILITY_OFFSET = 1.0
_BOX_NMS_THRESH = 0.7
_MIN_AREA_FRACTION = 0.001
_HALF_COVERED = 0.5 - 1e-4


def select_masks(
    masks: npt.NDArray[np.bool_],
    scores: npt.ArrayLike,
    max_masks: int = MAX_MASKS_PER_VIEW,
    min_area: int = 0,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
    s = np.asarray(scores, dtype=np.float32)
    areas = masks.sum(axis=(1, 2))
    candidates = np.flatnonzero(areas >= min_area)
    order = candidates[np.argsort(-s[candidates], kind="stable")][:max_masks]
    return masks[order].astype(np.uint8), s[order]


def mask_input_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    scale = long_side / max(width, height)
    if scale >= 1.0:
        return width, height
    return max(1, round(width * scale)), max(1, round(height * scale))


def box_weights(source: int, target: int) -> npt.NDArray[np.float32]:
    scale = source / target
    reach = max(scale, 1.0) / 2
    centers = (np.arange(target) + 0.5) * scale
    first = np.maximum((centers - reach + 0.5).astype(int), 0)
    last = np.minimum((centers + reach + 0.5).astype(int), source)
    pixels = np.arange(source)
    inside = (pixels >= first[:, None]) & (pixels < last[:, None])
    return (inside / inside.sum(axis=1, keepdims=True)).astype(np.float32)


def segment_photos[P, M](
    paths: Sequence[Path],
    load: Callable[[Path], P],
    segment: Callable[[P], M],
    checkpoint: Callable[[], None] | None = None,
) -> list[M]:
    segmented: list[M] = []
    with ThreadPoolExecutor(1) as loader:
        upcoming = loader.submit(load, paths[0]) if paths else None
        for number in range(len(paths)):
            if checkpoint is not None:
                checkpoint()
            assert upcoming is not None
            photo = upcoming.result()
            if number + 1 < len(paths):
                upcoming = loader.submit(load, paths[number + 1])
            segmented.append(segment(photo))
    return segmented


def load_photo(path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as photo:
        rgb = photo.convert("RGB")
    rgb = rgb.resize(mask_input_size(*rgb.size, _MASK_LONG_SIDE))
    return np.array(rgb)


class CudaStopwatch:
    def __init__(self) -> None:
        self._laps: list[tuple[str, Any, Any]] = []
        self._last: Any = None

    def start(self) -> None:
        self._last = self._record()

    def lap(self, part: str) -> None:
        now = self._record()
        self._laps.append((part, self._last, now))
        self._last = now

    def seconds(self, part: str) -> float:
        import torch

        torch.cuda.synchronize()
        laps = [begin.elapsed_time(end) for name, begin, end in self._laps if name == part]
        milliseconds = sum(laps)
        return milliseconds / 1000

    @staticmethod
    def _record() -> Any:
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event


class PointGridSegmenter:
    def __init__(self, predictor: Any, stopwatch: CudaStopwatch) -> None:
        self.points_per_batch = _POINTS_PER_BATCH
        self._predictor = predictor
        self._stopwatch = stopwatch

    def segment(self, photo: npt.NDArray[np.uint8], width: int, height: int) -> ViewMasks:
        import torch

        while True:
            try:
                return self._segment(photo, width, height)
            except torch.OutOfMemoryError:
                if self.points_per_batch <= _MIN_POINTS_PER_BATCH:
                    raise
            self.points_per_batch //= 2
            logger.warning("SAM2 ran out of GPU memory; {} points at once", self.points_per_batch)
            free_gpu_memory()

    def _segment(self, photo: npt.NDArray[np.uint8], width: int, height: int) -> ViewMasks:
        import torch
        from sam2.utils.amg import build_point_grid
        from torchvision.ops import nms

        self._stopwatch.start()
        self._predictor.set_image(photo)
        photo_height, photo_width = photo.shape[:2]
        grid = build_point_grid(_POINTS_PER_SIDE) * np.array([photo_width, photo_height])
        points = self._predictor._transforms.transform_coords(
            torch.as_tensor(grid, dtype=torch.float32, device=self._predictor.device),
            normalize=True,
            orig_hw=(photo_height, photo_width),
        )
        rows = self._on_device(box_weights(photo_height, height))
        columns = self._on_device(box_weights(photo_width, width)).T
        found = []
        for batch in points.split(self.points_per_batch):
            logits, ious = self._decode(batch)
            self._stopwatch.lap("model")
            for part, part_ious in zip(
                logits.split(_MASKS_PER_RESIZE), ious.split(_MASKS_PER_RESIZE), strict=True
            ):
                found.append(
                    self._stable_masks(part, part_ious, (photo_height, photo_width), rows, columns)
                )
            self._stopwatch.lap("masks")
        masks, boxes, scores = (torch.cat(parts) for parts in zip(*found, strict=True))
        kept = nms(boxes, scores, _BOX_NMS_THRESH)
        selected, selected_scores = select_masks(
            masks[kept].cpu().numpy(),
            scores[kept].cpu().numpy(),
            min_area=int(_MIN_AREA_FRACTION * height * width),
        )
        self._stopwatch.lap("masks")
        return ViewMasks(masks=selected, scores=selected_scores)

    def _decode(self, points: Any) -> tuple[Any, Any]:
        import torch

        model, features = self._predictor.model, self._predictor._features
        labels = torch.ones((len(points), 1), dtype=torch.int, device=points.device)
        sparse, dense = model.sam_prompt_encoder(
            points=(points[:, None], labels), boxes=None, masks=None
        )
        logits, ious, _, _ = model.sam_mask_decoder(
            image_embeddings=features["image_embed"],
            image_pe=model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
            repeat_image=True,
            high_res_features=features["high_res_feats"],
        )
        good = ious > _PRED_IOU_THRESH
        return logits[good], ious[good]

    def _stable_masks(
        self, logits: Any, ious: Any, photo_size: tuple[int, int], rows: Any, columns: Any
    ) -> tuple[Any, Any, Any]:
        import torch
        from sam2.utils.amg import batched_mask_to_box, calculate_stability_score

        resized = torch.nn.functional.interpolate(
            logits[:, None].float(), photo_size, mode="bilinear", align_corners=False
        )[:, 0]
        stable = calculate_stability_score(resized, 0.0, _STABILITY_OFFSET)
        kept = stable >= _STABILITY_SCORE_THRESH
        masks = resized[kept] > 0.0
        with torch.autocast(masks.device.type, enabled=False):
            covered = rows @ masks.float() @ columns
        return covered >= _HALF_COVERED, batched_mask_to_box(masks).float(), ious[kept].float()

    def _on_device(self, weights: npt.NDArray[np.float32]) -> Any:
        import torch

        return torch.as_tensor(weights, device=self._predictor.device)


class SAM2Masker:
    def __init__(self) -> None:
        self._predictor: Any = None

    def _load(self) -> Any:
        if self._predictor is None:
            from sam2.build_sam import build_sam2_hf
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._predictor = SAM2ImagePredictor(build_sam2_hf(_MODEL_ID, device="cuda"))
        return self._predictor

    def masks_for(
        self,
        view_data: ViewData,
        image_paths: Sequence[Path],
        checkpoint: Callable[[], None] | None = None,
    ) -> list[ViewMasks]:
        try:
            return self._generate(view_data, image_paths, checkpoint)
        finally:
            self._predictor = None
            free_gpu_memory()

    def _generate(
        self,
        view_data: ViewData,
        image_paths: Sequence[Path],
        checkpoint: Callable[[], None] | None,
    ) -> list[ViewMasks]:
        import torch

        stopwatch = CudaStopwatch()
        segmenter = PointGridSegmenter(self._load(), stopwatch)
        _, height, width, _ = view_data.images.shape
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            found = segment_photos(
                image_paths,
                load_photo,
                lambda photo: segmenter.segment(photo, width, height),
                checkpoint,
            )
        logger.info(
            "Masked {} Views in {:.1f} s: SAM2 {:.1f} s, mask filtering {:.1f} s; "
            "{} points at once, peak GPU memory {:.1f} GiB on {}",
            len(found),
            time.perf_counter() - started,
            stopwatch.seconds("model"),
            stopwatch.seconds("masks"),
            segmenter.points_per_batch,
            torch.cuda.max_memory_allocated() / 2**30,
            torch.cuda.get_device_name(),
        )
        return found
