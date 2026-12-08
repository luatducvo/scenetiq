import numpy as np
import pytest

from scenetiq.domain.scene import Camera
from scenetiq.evaluation.inputs import mesh_point_spacing, mesh_scene, truth_instance_map
from scenetiq.reconstruction.view_data import ViewData

VERTICES = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]])
TRIANGLES = np.array([[0, 1, 2], [0, 1, 3]])


def test_mesh_point_spacing_is_the_median_edge_length() -> None:
    assert mesh_point_spacing(VERTICES, [[0, 1, 2]]) == pytest.approx(0.1)


def test_mesh_scene_turns_z_up_into_minus_y_up_with_its_cameras() -> None:
    camera = Camera(np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32), 4, 4)
    views = ViewData(np.zeros((1, 4, 4, 3), np.uint8), np.ones((1, 4, 4), np.float32), [camera])
    scene = mesh_scene(VERTICES, np.zeros((4, 3), np.uint8), TRIANGLES, views)
    np.testing.assert_allclose(scene.points[3], [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        scene.views.cameras[0].cam_to_world[:3, 2], [0.0, -1.0, 0.0], atol=1e-6
    )
    assert scene.gravity_aligned
    kept = mesh_scene(VERTICES, np.zeros((4, 3), np.uint8), TRIANGLES, views, views_aligned=True)
    np.testing.assert_array_equal(kept.views.cameras[0].cam_to_world, np.eye(4))


def test_truth_instance_map_gives_every_instance_full_confidence() -> None:
    instance_map = truth_instance_map([3, -1, 3, 7])
    assert instance_map.confidences == {3: 1.0, 7: 1.0}
