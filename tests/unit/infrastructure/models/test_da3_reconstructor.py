import numpy as np
import pytest

from scenetiq.infrastructure.models.da3_reconstructor import _camera_from_da3, _confident_depth


def test_confident_depth_zeroes_unreliable_pixels() -> None:
    depth = np.array([[1.0, -1.0, np.nan], [20.0, 3.0, 4.0]])
    conf = np.array([[0.9, 0.9, 0.9], [0.9, 0.1, 0.9]])
    result = _confident_depth(depth, conf, min_conf=0.5, max_depth=12.0)
    np.testing.assert_array_equal(result, [[1.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    assert result.dtype == np.float32


def test_confident_depth_needs_matching_shapes() -> None:
    with pytest.raises(ValueError, match="confidence shape"):
        _confident_depth(np.zeros((2, 2)), np.zeros((2, 3)), 0.5, 12.0)


def test_camera_from_da3_inverts_the_extrinsic() -> None:
    w2c = np.hstack([np.eye(3), [[1.0], [2.0], [3.0]]])
    intrinsics = np.diag([500.0, 500.0, 1.0])
    camera = _camera_from_da3(w2c, intrinsics, height=480, width=640)
    np.testing.assert_allclose(camera.cam_to_world[:3, 3], [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(camera.intrinsics, intrinsics)
    assert (camera.width, camera.height) == (640, 480)
