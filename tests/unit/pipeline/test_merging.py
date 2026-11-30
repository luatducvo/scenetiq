import numpy as np
import pytest

from scenetiq.pipeline.stages.merging import labels_to_instance_ids, merge_instances
from scenetiq.pipeline.view_data import ViewData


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
