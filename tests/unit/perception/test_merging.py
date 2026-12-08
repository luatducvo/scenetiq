import numpy as np
import pytest

from scenetiq.perception.merging import (
    labels_to_instance_ids,
    merge_instances,
    split_disconnected,
)
from scenetiq.reconstruction.view_data import ViewData


def test_labels_to_instance_ids_numbers_by_size_and_drops_small_ones() -> None:
    ids = labels_to_instance_ids([0, 7, 7, 5, 5, 5, 9], min_points=2)
    np.testing.assert_array_equal(ids, [-1, 1, 1, 0, 0, 0, -1])
    assert ids.dtype == np.int32


def empty_views() -> ViewData:
    return ViewData(
        images=np.zeros((0, 1, 1, 3), np.uint8), depth=np.zeros((0, 1, 1), np.float32), cameras=[]
    )


def test_merge_instances_needs_enough_points() -> None:
    points = np.zeros((4, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="only 4 points"):
        merge_instances(points, np.arange(4), empty_views(), [])


def test_merge_instances_needs_several_primitives() -> None:
    points = np.zeros((10, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="only 1 primitive"):
        merge_instances(points, np.zeros(10), empty_views(), [])


def test_split_disconnected_separates_far_apart_clusters() -> None:
    points = np.array(
        [[0.0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [1.0, 0, 0], [1.01, 0, 0], [5.0, 0, 0]],
        dtype=np.float32,
    )
    ids = np.array([0, 0, 0, 0, 0, -1])
    split = split_disconnected(points, ids, radius=0.05, min_points=2)
    assert split[0] == split[1] == split[2]
    assert split[3] == split[4] != split[0]
    assert split[5] == -1
    assert split_disconnected(points, ids, radius=0.05, min_points=3).tolist() == [
        0,
        0,
        0,
        -1,
        -1,
        -1,
    ]
