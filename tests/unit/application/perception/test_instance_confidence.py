import numpy as np
import pytest

from scenetiq.application.perception.instance_confidence import instance_confidence
from scenetiq.domain.camera import Camera
from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import ViewData

CAMERA = Camera(
    cam_to_world=np.eye(4, dtype=np.float32),
    intrinsics=np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32),
    width=10,
    height=10,
)


def _view(masks: np.ndarray, scores: list[float]) -> tuple[ViewData, list[ViewMasks]]:
    data = ViewData(
        images=np.zeros((1, 10, 10, 3), np.uint8),
        depth=np.full((1, 10, 10), 2.0, np.float32),
        cameras=[CAMERA],
    )
    return data, [ViewMasks(masks.astype(np.uint8), np.asarray(scores, np.float32))]


def _plane() -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(10), np.arange(10))
    points = np.stack([(xs - 5) / 5.0, (ys - 5) / 5.0, np.full(xs.shape, 2.0)], -1)
    ids = np.where(xs < 5, 0, 1)
    return points.reshape(-1, 3).astype(np.float32), ids.reshape(-1)


def test_a_mask_that_matches_an_instance_gives_it_high_confidence() -> None:
    points, ids = _plane()
    masks = np.zeros((1, 10, 10), bool)
    masks[0, :, :5] = True
    data, view_masks = _view(masks, [0.9])
    confidence = instance_confidence(points, ids, data, view_masks, min_visible=1)
    assert confidence[0] == pytest.approx(0.9)
    assert confidence[1] == 0.0


def test_a_mask_spanning_two_instances_lowers_both() -> None:
    points, ids = _plane()
    data, view_masks = _view(np.ones((1, 10, 10), bool), [1.0])
    confidence = instance_confidence(points, ids, data, view_masks, min_visible=1)
    assert confidence[0] == confidence[1] == 0.5


def test_views_without_masks_do_not_lower_confidence() -> None:
    points, ids = _plane()
    masks = np.zeros((1, 10, 10), bool)
    masks[0, :, :5] = True
    data, view_masks = _view(masks, [0.9])
    doubled = ViewData(
        images=np.concatenate([data.images, data.images]),
        depth=np.concatenate([data.depth, data.depth]),
        cameras=[CAMERA, CAMERA],
    )
    empty = ViewMasks(np.zeros((0, 10, 10), np.uint8), np.zeros(0, np.float32))
    confidence = instance_confidence(points, ids, doubled, [*view_masks, empty], min_visible=1)
    assert confidence[0] == pytest.approx(0.9)
