import numpy as np
from PIL import Image

from scenetiq.infrastructure.models.sam2_masker import (
    box_weights,
    mask_input_size,
    select_masks,
)


def test_select_masks_drops_small_masks_and_sorts_by_score() -> None:
    masks = np.zeros((3, 2, 2), dtype=bool)
    masks[0] = True
    masks[1, 0, 0] = True
    masks[2, 0] = True
    kept, scores = select_masks(masks, [0.5, 0.9, 0.7], min_area=2)
    np.testing.assert_array_equal(kept, masks[[2, 0]].astype(np.uint8))
    np.testing.assert_allclose(scores, [0.7, 0.5])
    assert kept.dtype == np.uint8


def test_select_masks_keeps_at_most_max_masks() -> None:
    masks = np.ones((3, 2, 2), dtype=bool)
    kept, scores = select_masks(masks, [0.1, 0.3, 0.2], max_masks=1)
    assert len(kept) == 1
    np.testing.assert_allclose(scores, [0.3])


def test_select_masks_of_a_photo_without_masks_is_empty() -> None:
    kept, scores = select_masks(np.zeros((0, 3, 4), dtype=bool), [], min_area=1)
    assert kept.shape == (0, 3, 4)
    assert len(scores) == 0


def test_mask_input_size_shrinks_to_the_long_side_only() -> None:
    assert mask_input_size(1920, 1440, 1024) == (1024, 768)
    assert mask_input_size(640, 480, 1024) == (640, 480)


def test_box_weights_average_the_pixels_under_each_target_pixel() -> None:
    assert box_weights(4, 2).tolist() == [[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]]
    np.testing.assert_array_equal(box_weights(3, 3), np.eye(3))
    assert box_weights(2, 4).argmax(axis=1).tolist() == [0, 0, 1, 1]


def test_box_weights_shrink_a_mask_as_pillow_does() -> None:
    mask = np.zeros((768, 1024), dtype=bool)
    mask[100:333, 57:801] = True
    mask[400:407, 10:900] = True
    small = box_weights(768, 378) @ mask.astype(np.float32) @ box_weights(1024, 504).T
    reference = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (504, 378), Image.Resampling.BOX
    )
    differing = (small >= 0.5 - 1e-4) != (np.asarray(reference) >= 128)
    assert differing.mean() < 1e-3
