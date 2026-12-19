import pytest

from scenetiq.application.grounding.captioning import fit_pixels


def test_fit_pixels_keeps_small_images() -> None:
    assert fit_pixels(100, 100, 20_000) == (100, 100)


def test_fit_pixels_shrinks_and_keeps_the_aspect() -> None:
    width, height = fit_pixels(1000, 500, 448 * 448)
    assert width * height <= 448 * 448
    assert width / height == pytest.approx(2.0, rel=0.01)


def test_fit_pixels_never_returns_zero() -> None:
    width, height = fit_pixels(1, 1_000_000, 100)
    assert width == 1
    assert height == 10_000
