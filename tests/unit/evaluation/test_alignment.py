import numpy as np
import pytest

from scenetiq.evaluation.alignment import Similarity, refine_icp, trajectory_error, umeyama


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_umeyama_recovers_a_similarity() -> None:
    rng = np.random.default_rng(0)
    source = rng.normal(size=(20, 3))
    truth = Similarity(2.5, _rotation(0.7), np.array([1.0, -2.0, 3.0]))
    found = umeyama(source, truth.apply(source))
    assert found.scale == pytest.approx(2.5)
    np.testing.assert_allclose(found.rotation, truth.rotation, atol=1e-9)
    np.testing.assert_allclose(found.translation, truth.translation, atol=1e-9)


def test_umeyama_without_scale_keeps_unit_scale() -> None:
    rng = np.random.default_rng(1)
    source = rng.normal(size=(10, 3))
    found = umeyama(source, source * 3.0, with_scale=False)
    assert found.scale == 1.0


def test_umeyama_refuses_too_few_or_mismatched_points() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        umeyama(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="one shape"):
        umeyama(np.zeros((4, 3)), np.zeros((5, 3)))


def test_then_composes_in_order() -> None:
    first = Similarity(2.0, _rotation(0.3), np.array([1.0, 0.0, 0.0]))
    second = Similarity(0.5, _rotation(-1.1), np.array([0.0, 2.0, 0.0]))
    point = np.array([[0.2, -0.4, 1.5]])
    np.testing.assert_allclose(
        first.then(second).apply(point), second.apply(first.apply(point)), atol=1e-12
    )


def test_trajectory_error_is_the_rms_distance() -> None:
    assert trajectory_error([[0, 0, 0], [0, 0, 0]], [[3, 4, 0], [0, 0, 0]]) == pytest.approx(
        np.sqrt(12.5)
    )


def test_refine_icp_removes_a_small_offset() -> None:
    rng = np.random.default_rng(2)
    target = rng.uniform(-1.0, 1.0, size=(2000, 3))
    initial = Similarity(1.0, _rotation(0.02), np.array([0.03, -0.02, 0.01]))
    refined = refine_icp(target, target, initial, max_distance=0.2)
    assert trajectory_error(refined.apply(target), target) < 1e-3


def test_similarity_inverse_undoes_it() -> None:
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    forward = Similarity(1.5, turn, np.array([0.2, -1.0, 3.0]))
    points = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
    assert forward.inverse().apply(forward.apply(points)) == pytest.approx(points)
