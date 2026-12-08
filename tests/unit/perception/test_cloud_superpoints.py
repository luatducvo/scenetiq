import numpy as np

from scenetiq.perception.cloud_superpoints import cloud_superpoints


def _corner() -> np.ndarray:
    steps = np.arange(12) * 0.02
    xs, ys = np.meshgrid(steps, steps)
    floor = np.stack([xs, np.zeros_like(xs), ys], -1).reshape(-1, 3)
    wall = np.stack([xs, ys + 0.24, np.zeros_like(xs)], -1).reshape(-1, 3)
    return np.concatenate([floor, wall]).astype(np.float32)


def test_two_planes_meeting_at_a_corner_form_two_superpoints() -> None:
    points = _corner()
    centres = np.array([[0.1, 0.6, 0.6]], np.float32)
    ids = cloud_superpoints(points, centres, k_thresh=0.01, min_verts=5)
    assert len(np.unique(ids)) == 2
    assert len(np.unique(ids[:144])) == 1
    assert len(np.unique(ids[144:])) == 1


def test_a_single_plane_is_one_superpoint() -> None:
    points = _corner()[:144]
    centres = np.array([[0.1, 0.5, 0.1]], np.float32)
    ids = cloud_superpoints(points, centres, min_verts=5)
    assert len(np.unique(ids)) == 1
