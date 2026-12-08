import math

import numpy as np
import pytest

from scenetiq.evaluation.depth import (
    depth_errors,
    grow_nearest,
    mesh_consistent_depth,
    rendered_depth,
)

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


def test_depth_errors_scale_the_prediction_and_skip_unknown_pixels() -> None:
    predicted = np.array([[1.0, 2.0], [0.0, 4.0]])
    truth = np.array([[2.0, 4.0], [3.0, 10.0]])
    abs_rel, delta1, count = depth_errors(predicted, truth, scale=2.0)
    assert count == 3
    assert abs_rel == pytest.approx(0.2 / 3)
    assert delta1 == pytest.approx(2 / 3)


def test_depth_errors_without_overlap_are_nan() -> None:
    abs_rel, _, count = depth_errors(np.zeros((2, 2)), np.ones((2, 2)), scale=1.0)
    assert count == 0
    assert math.isnan(abs_rel)
