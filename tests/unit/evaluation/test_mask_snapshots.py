import numpy as np

from scenetiq.domain.instance_map import ViewMasks
from scenetiq.evaluation.layer_snapshots import pack_masks, unpack_masks


def test_masks_round_trip_through_packed_bits() -> None:
    first = np.zeros((2, 3, 5), np.uint8)
    first[0, 1, 2] = 1
    first[1, :, 4] = 1
    masks = [
        ViewMasks(first, np.array([0.9, 0.8], np.float32)),
        ViewMasks(np.zeros((0, 3, 5), np.uint8), np.zeros(0, np.float32)),
    ]
    back = unpack_masks(pack_masks(masks, 3, 5), 3, 5)
    np.testing.assert_array_equal(back[0].masks, first)
    np.testing.assert_allclose(back[0].scores, [0.9, 0.8], rtol=1e-6)
    assert back[1].masks.shape == (0, 3, 5)
