import gzip

import numpy as np

from scenetiq.infrastructure.storage.viewer_cloud_codec import encode_viewer_cloud
from tests.support.viewer_cloud import decode_viewer_cloud


def test_points_colors_and_ids_come_back_in_order() -> None:
    rng = np.random.default_rng(0)
    points = rng.uniform(-3.0, 4.0, (500, 3)).astype(np.float32)
    colors = rng.integers(0, 256, (500, 3), dtype=np.uint8)
    ids = rng.integers(-1, 300, 500, dtype=np.int32)
    body = gzip.decompress(encode_viewer_cloud(points, colors, ids))
    decoded, decoded_colors, decoded_ids = decode_viewer_cloud(body)
    assert np.abs(decoded - points).max() < 7.0 / 65535
    assert np.array_equal(decoded_colors, colors)
    assert np.array_equal(decoded_ids, ids)


def test_a_cloud_without_extent_keeps_its_position() -> None:
    points = np.full((2, 3), 1.5, dtype=np.float32)
    encoded = encode_viewer_cloud(points, np.zeros((2, 3), np.uint8), np.zeros(2, np.int32))
    decoded, _, _ = decode_viewer_cloud(gzip.decompress(encoded))
    assert np.array_equal(decoded, points)


def test_an_empty_cloud_is_encoded() -> None:
    encoded = encode_viewer_cloud(
        np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8), np.empty(0, np.int32)
    )
    decoded, colors, ids = decode_viewer_cloud(gzip.decompress(encoded))
    assert (len(decoded), len(colors), len(ids)) == (0, 0, 0)
