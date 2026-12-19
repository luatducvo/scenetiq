import numpy as np

from scenetiq.domain.camera import Camera
from scenetiq.domain.scene_geometry import ViewData
from scenetiq.evaluation.layer_snapshots import pack_views, unpack_views


def test_views_round_trip_through_packed_arrays() -> None:
    camera = Camera(
        cam_to_world=np.eye(4, dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
        width=5,
        height=3,
    )
    depth = (np.arange(30, dtype=np.float32).reshape(2, 3, 5) / 10).astype(np.float32)
    back = unpack_views(pack_views(ViewData(np.zeros((2, 3, 5, 3), np.uint8), depth, [camera] * 2)))
    np.testing.assert_allclose(back.depth, depth, atol=1e-2)
    assert back.cameras[1].width == 5
    assert back.cameras[1].height == 3
