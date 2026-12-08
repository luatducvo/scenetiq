from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from scenetiq.domain.scene import Camera, Stage
from scenetiq.perception import layer
from scenetiq.perception.layer import MaskClusteringPerception, PerceptionSettings, superpoints
from scenetiq.perception.mask_clustering import ClusterSettings
from scenetiq.perception.masking import ViewMasks
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.view_data import ViewData
from tests.support.fakes import FakeReporter

CAMERA = Camera(
    cam_to_world=np.eye(4, dtype=np.float32),
    intrinsics=np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32),
    width=10,
    height=10,
)


class FakeMasker:
    def __init__(self, masks: list[ViewMasks]) -> None:
        self.masks = masks
        self.calls = 0

    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]:
        self.calls += 1
        return self.masks


def _scene(view_count: int) -> SceneGeometry:
    xs, ys = np.meshgrid(np.arange(10), np.arange(10))
    points = np.stack([(xs - 5) / 5.0, (ys - 5) / 5.0, np.full(xs.shape, 2.0)], -1)
    data = ViewData(
        images=np.zeros((view_count, 10, 10, 3), np.uint8),
        depth=np.full((view_count, 10, 10), 2.0, np.float32),
        cameras=[CAMERA] * view_count,
    )
    return SceneGeometry(
        points=points.reshape(-1, 3).astype(np.float32),
        colors=np.zeros((100, 3), np.uint8),
        triangles=np.zeros((0, 3), np.int32),
        views=data,
        point_spacing=0.2,
        gravity_aligned=True,
    )


def _halves() -> ViewMasks:
    masks = np.zeros((2, 10, 10), np.uint8)
    masks[0, :, :5] = 1
    masks[1, :, 5:] = 1
    return ViewMasks(masks, np.array([0.9, 0.9], np.float32))


def test_mask_clustering_perception_skips_superpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer, "free_gpu_memory", lambda: None)
    settings = ClusterSettings(
        contain_fraction=0.8,
        consensus=0.9,
        min_mask_points=5,
        min_votes=2,
        min_instance_points=5,
    )
    masker = FakeMasker([_halves()] * 3)
    method = MaskClusteringPerception(masker, settings)
    reporter = FakeReporter()
    result = method.run(_scene(3), [], reporter)
    assert reporter.stages == [Stage.MASKING, Stage.MERGING]
    assert masker.calls == 1
    assert set(result.confidences) == {0, 1}


def test_a_scene_without_triangles_gets_cloud_superpoints() -> None:
    ids = superpoints(_scene(1), PerceptionSettings())
    assert ids.shape == (100,)
