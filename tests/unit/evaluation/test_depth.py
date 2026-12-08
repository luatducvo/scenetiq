import numpy as np

from scenetiq.evaluation.depth import grow_nearest, mesh_consistent_depth, rendered_depth

K = np.array([[2.0, 0.0, 2.0], [0.0, 2.0, 2.0], [0.0, 0.0, 1.0]])


def test_rendered_depth_keeps_the_nearest_point_per_pixel() -> None:
    points = [[0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]]
    rendered = rendered_depth(points, np.eye(4), K, 4, 4)
    assert rendered[2, 2] == 2.0
    assert np.isinf(rendered).sum() == 15


def test_grow_nearest_fills_neighbours_with_the_nearest_depth() -> None:
    rendered = np.full((3, 3), np.inf)
    rendered[1, 1] = 2.0
    grown = grow_nearest(rendered)
    assert grown[0, 1] == grown[1, 0] == grown[1, 1] == 2.0
    assert np.isinf(grown[0, 0])


def test_mesh_consistent_depth_drops_pixels_off_the_mesh() -> None:
    depth = np.full((4, 4), 2.0)
    depth[2, 2] = 2.05
    depth[0, 0] = 0.0
    depth[3, 3] = 5.0
    points = [[x, y, 2.0] for x in np.linspace(-1.0, 0.99, 40) for y in np.linspace(-1.0, 0.99, 40)]
    kept = mesh_consistent_depth(depth, np.eye(4), K, points, tolerance=0.05)
    assert kept[2, 2] == 2.05
    assert kept[0, 0] == 0.0
    assert kept[3, 3] == 0.0
    assert kept[1, 1] == 2.0
