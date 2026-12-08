import numpy as np
import pytest

from scenetiq.domain.scene import Camera
from scenetiq.reconstruction.point_cloud import (
    depth_point_cloud,
    estimate_normals,
    knn_indices,
    nearest_camera_direction,
)
from scenetiq.reconstruction.view_data import ViewData


def _camera(shift: float = 0.0) -> Camera:
    pose = np.eye(4, dtype=np.float32)
    pose[0, 3] = shift
    return Camera(
        cam_to_world=pose,
        intrinsics=np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32),
        width=10,
        height=10,
    )


def _views(count: int, depth: float = 2.0) -> ViewData:
    return ViewData(
        images=np.full((count, 10, 10, 3), 120, np.uint8),
        depth=np.full((count, 10, 10), depth, np.float32),
        cameras=[_camera() for _ in range(count)],
    )


def test_every_valid_pixel_becomes_a_point_on_the_plane() -> None:
    cloud = depth_point_cloud(_views(1), 0.01)
    assert len(cloud.points) == 100
    assert cloud.triangles.shape == (0, 3)
    assert np.allclose(cloud.points[:, 2], 2.0)
    assert cloud.point_spacing == 0.01
    assert not cloud.gravity_aligned
    assert (cloud.colors == 120).all()


def test_views_of_the_same_surface_share_voxels() -> None:
    assert len(depth_point_cloud(_views(3), 0.01).points) == 100


def test_a_coarse_voxel_merges_neighbouring_pixels() -> None:
    cloud = depth_point_cloud(_views(1), 1.0)
    assert len(cloud.points) < 100
    assert np.allclose(cloud.points[:, 2], 2.0)


def test_pixels_without_depth_are_dropped() -> None:
    views = _views(1)
    views.depth[0, :5] = 0.0
    assert len(depth_point_cloud(views, 0.01).points) == 50


def test_a_view_without_valid_depth_everywhere_is_an_error() -> None:
    with pytest.raises(RuntimeError):
        depth_point_cloud(_views(1, depth=0.0), 0.01)


def test_plane_normals_face_the_camera() -> None:
    xs, ys = np.meshgrid(np.arange(8), np.arange(8))
    points = np.stack([xs * 0.05, ys * 0.05, np.full(xs.shape, 2.0)], -1).reshape(-1, 3)
    points = points.astype(np.float32)
    toward = nearest_camera_direction(points, np.zeros((1, 3), np.float32))
    normals = estimate_normals(points, knn_indices(points, 8), toward)
    assert np.allclose(normals[:, 2], -1.0, atol=1e-3)
