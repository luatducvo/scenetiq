import numpy as np

from scenetiq.domain.vectors import l2_normalize


def test_l2_normalize_scales_to_unit_length() -> None:
    result = l2_normalize([3.0, 4.0])
    np.testing.assert_allclose(result, [0.6, 0.8])
    assert result.dtype == np.float32


def test_l2_normalize_keeps_the_zero_vector() -> None:
    np.testing.assert_array_equal(l2_normalize(np.zeros(3)), np.zeros(3))
