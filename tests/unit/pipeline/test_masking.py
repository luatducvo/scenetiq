import numpy as np

from scenetiq.pipeline.stages.masking import select_masks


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
