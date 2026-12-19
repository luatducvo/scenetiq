import numpy as np

from scenetiq.infrastructure.models.sam2_masker import (
    downsample_masks,
    mask_input_size,
    select_masks,
    view_masks,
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


def test_mask_input_size_shrinks_to_the_long_side_only() -> None:
    assert mask_input_size(1920, 1440, 1024) == (1024, 768)
    assert mask_input_size(640, 480, 1024) == (640, 480)


def test_downsample_masks_keeps_pixels_mostly_covered() -> None:
    mask = np.zeros((1, 4, 4), dtype=bool)
    mask[0, :2, :2] = True
    mask[0, 2, 2] = True
    small = downsample_masks(mask, 2, 2)
    assert small.tolist() == [[[True, False], [False, False]]]
    assert downsample_masks(mask, 4, 4).sum() == 5


def test_view_masks_of_a_photo_without_masks_are_empty() -> None:
    found = view_masks([], 4, 3)
    assert found.masks.shape == (0, 3, 4)
    assert len(found.scores) == 0


def test_view_masks_are_shrunk_and_sorted_by_score() -> None:
    left, right = np.zeros((4, 4), dtype=bool), np.zeros((4, 4), dtype=bool)
    left[:, :2] = True
    right[:, 2:] = True
    found = view_masks(
        [
            {"segmentation": left, "predicted_iou": 0.8},
            {"segmentation": right, "predicted_iou": 0.9},
        ],
        2,
        2,
    )
    assert found.masks.tolist() == [[[0, 1], [0, 1]], [[1, 0], [1, 0]]]
    np.testing.assert_allclose(found.scores, [0.9, 0.8])
