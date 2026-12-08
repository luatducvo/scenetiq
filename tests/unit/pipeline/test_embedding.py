import numpy as np

from scenetiq.domain.scene import Camera
from scenetiq.pipeline.stages.embedding import (
    crop_box,
    instance_mask,
    select_views,
    splat_radius,
    visible_pixels,
)


def ints(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def test_select_views_keeps_the_best_views_with_enough_pixels() -> None:
    assert select_views([10, 50, 40, 5], top_k=2, min_pixels=20) == [1, 2]
    assert select_views([10, 50, 40, 5], top_k=2, min_pixels=45) == [1]
    assert select_views([30, 30, 30], top_k=2, min_pixels=0) == [0, 1]


def test_splat_radius_grows_with_closeness_and_is_clipped() -> None:
    z = np.array([1.0, 0.1, 0.001], dtype=np.float32)
    np.testing.assert_array_equal(splat_radius(z, 100.0, 0.02, 12), [1, 10, 12])


def test_crop_box() -> None:
    u, v = ints(10, 19), ints(5, 9)
    assert crop_box(u, v, 0.0, 100, 100) == (10, 5, 20, 10)
    assert crop_box(u, v, 0.5, 100, 100) == (5, 2, 25, 13)
    assert crop_box(ints(0, 9), ints(0, 9), 1.0, 15, 15) == (0, 0, 15, 15)


def test_crop_box_has_a_minimum_size() -> None:
    left, top, right, bottom = crop_box(ints(50), ints(50), 0.0, 100, 100, min_size=16)
    assert right - left >= 16
    assert bottom - top >= 16


def test_instance_mask_draws_a_square_per_pixel() -> None:
    mask = instance_mask(ints(2, 5), ints(3, 0), ints(1, 0), width=6, height=6)
    expected = np.zeros((6, 6), dtype=bool)
    expected[2:5, 1:4] = True
    expected[0, 5] = True
    np.testing.assert_array_equal(mask, expected)


def test_visible_pixels_keeps_points_the_depth_agrees_with() -> None:
    camera = Camera(
        cam_to_world=np.eye(4, dtype=np.float32),
        intrinsics=np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32),
        width=10,
        height=10,
    )
    depth = np.full((10, 10), 2.0, dtype=np.float32)
    points = np.array(
        [[0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0], [10.0, 0.0, 2.0], [0.2, 0.4, 2.0]],
        dtype=np.float32,
    )
    u, v, _ = visible_pixels(points, camera, depth, rtol=0.05)
    np.testing.assert_array_equal(u, [5, 6])
    np.testing.assert_array_equal(v, [5, 7])
