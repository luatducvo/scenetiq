import numpy as np

from scenetiq.domain.scene import Camera
from scenetiq.pipeline.snapshot import pack_segmentation, unpack_segmentation
from scenetiq.pipeline.stages.masking import ViewMasks
from scenetiq.pipeline.view_data import ViewData


def test_segmentation_round_trips_through_packed_arrays() -> None:
    camera = Camera(
        cam_to_world=np.eye(4, dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
        width=5,
        height=3,
    )
    depth = (np.arange(30, dtype=np.float32).reshape(2, 3, 5) / 10).astype(np.float32)
    data = ViewData(np.zeros((2, 3, 5, 3), np.uint8), depth, [camera, camera])
    first = np.zeros((2, 3, 5), np.uint8)
    first[0, 1, 2] = 1
    first[1, :, 4] = 1
    masks = [
        ViewMasks(first, np.array([0.9, 0.8], np.float32)),
        ViewMasks(np.zeros((0, 3, 5), np.uint8), np.zeros(0, np.float32)),
    ]
    back, back_masks = unpack_segmentation(pack_segmentation(data, masks))
    np.testing.assert_allclose(back.depth, depth, atol=1e-2)
    assert back.cameras[1].width == 5
    np.testing.assert_array_equal(back_masks[0].masks, first)
    np.testing.assert_allclose(back_masks[0].scores, [0.9, 0.8], rtol=1e-6)
    assert back_masks[1].masks.shape == (0, 3, 5)
