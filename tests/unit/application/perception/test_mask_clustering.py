import numpy as np

from scenetiq.application.perception.mask_clustering import (
    ClusterSettings,
    cluster_masks,
    labels_to_instance_ids,
)
from scenetiq.domain.camera import Camera
from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import ViewData

CAMERA = Camera(
    cam_to_world=np.eye(4, dtype=np.float32),
    intrinsics=np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32),
    width=10,
    height=10,
)
SETTINGS = ClusterSettings(
    contain_fraction=0.8,
    consensus=0.9,
    min_observers=2,
    min_mask_points=5,
    min_votes=2,
    min_instance_points=5,
    stride=1,
)


def _scene(view_count: int) -> tuple[np.ndarray, ViewData]:
    xs, ys = np.meshgrid(np.arange(10), np.arange(10))
    points = np.stack([(xs - 5) / 5.0, (ys - 5) / 5.0, np.full(xs.shape, 2.0)], -1)
    data = ViewData(
        images=np.zeros((view_count, 10, 10, 3), np.uint8),
        depth=np.full((view_count, 10, 10), 2.0, np.float32),
        cameras=[CAMERA] * view_count,
    )
    return points.reshape(-1, 3).astype(np.float32), data


def _halves(split: int) -> ViewMasks:
    masks = np.zeros((2, 10, 10), np.uint8)
    masks[0, :, :split] = 1
    masks[1, :, split:] = 1
    return ViewMasks(masks, np.array([0.9, 0.9], np.float32))


def test_masks_that_agree_across_views_form_one_instance_each() -> None:
    points, data = _scene(3)
    result = cluster_masks(points, data, [_halves(5)] * 3, SETTINGS)
    ids = result.instance_ids.reshape(10, 10)
    assert len(np.unique(ids[:, :5])) == 1
    assert len(np.unique(ids[:, 5:])) == 1
    assert ids[0, 0] != ids[0, 9]
    assert (ids >= 0).all()
    assert set(result.confidences) == {0, 1}


def test_masks_that_disagree_do_not_merge() -> None:
    points, data = _scene(2)
    result = cluster_masks(points, data, [_halves(5), _halves(3)], SETTINGS)
    assert (result.instance_ids == -1).all()


def test_masks_seen_in_one_view_only_make_no_instance() -> None:
    points, data = _scene(1)
    result = cluster_masks(points, data, [_halves(5)], SETTINGS)
    assert (result.instance_ids == -1).all()


def test_labels_to_instance_ids_numbers_by_size_and_drops_small_ones() -> None:
    ids = labels_to_instance_ids([0, 7, 7, 5, 5, 5, 9], min_points=2)
    np.testing.assert_array_equal(ids, [-1, 1, 1, 0, 0, 0, -1])
    assert ids.dtype == np.int32
