from pathlib import Path

import numpy as np

from scenetiq.application.perception.view_selection import covering_views, masks_for_views
from scenetiq.domain.camera import Camera
from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import ViewData

K = np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32)
FORWARD = np.eye(4, dtype=np.float32)
BACKWARD = np.diag([-1.0, 1.0, -1.0, 1.0]).astype(np.float32)


def views(*poses: np.ndarray) -> ViewData:
    return ViewData(
        images=np.zeros((len(poses), 10, 10, 3), np.uint8),
        depth=np.full((len(poses), 10, 10), 2.0, np.float32),
        cameras=[Camera(pose, K, 10, 10) for pose in poses],
    )


def plane() -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(10), np.arange(10))
    points = np.stack([(xs - 5) / 5.0, (ys - 5) / 5.0, np.full(xs.shape, 2.0)], -1)
    return points.reshape(-1, 3).astype(np.float32)


def test_covering_views_skip_a_view_that_sees_nothing_new() -> None:
    data = views(FORWARD, BACKWARD, FORWARD)
    assert covering_views(plane(), data, 1) == [0]
    assert covering_views(plane(), data, 2) == [0, 2]
    assert covering_views(plane(), data, 5) == [0, 1, 2]


class CountingMasker:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def masks_for(self, view_data, image_paths, checkpoint):
        self.calls.append(len(view_data))
        return [
            ViewMasks(np.ones((1, 10, 10), np.uint8), np.ones(1, np.float32)) for _ in image_paths
        ]


def test_views_left_out_of_masking_get_no_masks() -> None:
    masker = CountingMasker()
    data = views(FORWARD, BACKWARD, FORWARD)
    paths = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
    found = masks_for_views(masker, plane(), data, paths, lambda: None, 2)
    assert masker.calls == [2]
    assert [len(m.masks) for m in found] == [1, 0, 1]


def test_without_a_limit_every_view_is_masked() -> None:
    masker = CountingMasker()
    data = views(FORWARD, BACKWARD)
    found = masks_for_views(
        masker, plane(), data, [Path("a.jpg"), Path("b.jpg")], lambda: None, None
    )
    assert masker.calls == [2]
    assert len(found) == 2
