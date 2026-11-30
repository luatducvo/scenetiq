import numpy as np

from scenetiq.pipeline.cameras import c2w_to_w2c, w2c_to_c2w


def pose(angle: float, translation: tuple[float, float, float]) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = translation
    return m


def test_w2c_to_c2w_inverts_the_pose() -> None:
    w2c = pose(0.7, (1.0, -2.0, 3.0))
    c2w = w2c_to_c2w(w2c)
    assert c2w.dtype == np.float32
    np.testing.assert_allclose(c2w @ w2c, np.eye(4), atol=1e-6)


def test_round_trip_returns_the_pose() -> None:
    c2w = pose(-1.2, (0.5, 0.0, -4.0))
    np.testing.assert_allclose(w2c_to_c2w(c2w_to_w2c(c2w)), c2w, atol=1e-6)


def test_accepts_a_3x4_extrinsic() -> None:
    w2c = pose(0.3, (1.0, 2.0, 3.0))
    np.testing.assert_allclose(w2c_to_c2w(w2c[:3]), w2c_to_c2w(w2c), atol=1e-6)
