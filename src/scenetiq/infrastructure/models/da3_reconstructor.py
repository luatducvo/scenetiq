from typing import Any

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Camera, w2c_to_c2w
from scenetiq.domain.capture import View
from scenetiq.domain.scene_geometry import ViewData
from scenetiq.infrastructure.models.gpu_memory import free_gpu_memory

_MODEL_ID = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
_PROCESS_RES = 504
_PROCESS_RES_METHOD = "upper_bound_resize"
_REF_VIEW_STRATEGY = "saddle_balanced"
_CONF_PERCENTILE = 30.0
_MAX_DEPTH = 12.0


class DA3Reconstructor:
    def __init__(self) -> None:
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from depth_anything_3.api import DepthAnything3

            self._model = DepthAnything3.from_pretrained(_MODEL_ID).to("cuda")
        return self._model

    def _predict(self, views: list[View]) -> Any:
        import torch

        model = self._load()
        with torch.inference_mode():
            return model.inference(
                image=[str(v.path) for v in views],
                process_res=_PROCESS_RES,
                process_res_method=_PROCESS_RES_METHOD,
                ref_view_strategy=_REF_VIEW_STRATEGY,
                use_ray_pose=False,
            )

    def reconstruct(self, views: list[View]) -> ViewData:
        try:
            pred = self._predict(views)
        finally:
            self._model = None
            free_gpu_memory()
        depth = np.asarray(pred.depth, dtype=np.float32)
        conf = np.asarray(pred.conf, dtype=np.float32)
        images = np.asarray(pred.processed_images, dtype=np.uint8)
        _, height, width = depth.shape
        min_conf = float(np.percentile(conf, _CONF_PERCENTILE))
        cameras = [
            _camera_from_da3(pred.extrinsics[i], pred.intrinsics[i], height=height, width=width)
            for i in range(len(views))
        ]
        filtered = np.stack(
            [_confident_depth(depth[i], conf[i], min_conf, _MAX_DEPTH) for i in range(len(views))]
        )
        return ViewData(images=images, depth=filtered, cameras=cameras)


def _camera_from_da3(
    w2c: npt.ArrayLike, intrinsics: npt.ArrayLike, height: int, width: int
) -> Camera:
    return Camera(
        cam_to_world=w2c_to_c2w(w2c),
        intrinsics=np.asarray(intrinsics, dtype=np.float32),
        width=width,
        height=height,
    )


def _confident_depth(
    depth: npt.ArrayLike, conf: npt.ArrayLike, min_conf: float, max_depth: float
) -> FloatArray:
    d = np.asarray(depth, dtype=np.float32)
    c = np.asarray(conf, dtype=np.float32)
    if d.shape != c.shape:
        raise ValueError(f"depth shape {d.shape} != confidence shape {c.shape}")
    keep = np.isfinite(d) & (d > 0) & (d <= max_depth) & (c >= min_conf)
    return np.where(keep, d, 0.0).astype(np.float32)
