import io
import struct
import zlib

import numpy as np
import pytest

from scenetiq.evaluation.sens import index_frames, read_color, read_depth, read_header

WIDTH, HEIGHT = 4, 2


def matrix(value: float) -> bytes:
    return (np.eye(4, dtype="<f4") * value).tobytes()


def header(version: int = 4, depth_compression: int = 1) -> bytes:
    name = b"sensor"
    return (
        struct.pack("<IQ", version, len(name))
        + name
        + matrix(2.0)
        + matrix(3.0)
        + matrix(4.0)
        + matrix(5.0)
        + struct.pack("<ii", 2, depth_compression)
        + struct.pack("<IIII", 8, 6, WIDTH, HEIGHT)
        + struct.pack("<f", 1000.0)
        + struct.pack("<Q", 2)
    )


def frame(pose_value: float, color: bytes, depth: np.ndarray, compress: bool) -> bytes:
    raw = depth.astype("<u2").tobytes()
    packed = zlib.compress(raw) if compress else raw
    return matrix(pose_value) + struct.pack("<QQQQ", 1, 2, len(color), len(packed)) + color + packed


def test_a_sens_file_is_indexed_and_decoded() -> None:
    depth = np.arange(WIDTH * HEIGHT, dtype=np.uint16).reshape(HEIGHT, WIDTH) * 100
    data = header() + frame(1.0, b"jpeg-a", depth, True) + frame(7.0, b"jpeg-bb", depth + 1, True)
    stream = io.BytesIO(data)
    head = read_header(stream)
    assert head.frames == 2
    assert head.color_intrinsics[0, 0] == pytest.approx(2.0)
    assert head.depth_intrinsics[0, 0] == pytest.approx(4.0)
    assert (head.color_width, head.depth_height) == (8, HEIGHT)
    frames = index_frames(stream, head)
    assert [f.index for f in frames] == [0, 1]
    assert frames[1].cam_to_world[0, 0] == pytest.approx(7.0)
    assert read_color(stream, head, frames[1]) == b"jpeg-bb"
    metres = read_depth(stream, head, frames[0])
    assert metres.shape == (HEIGHT, WIDTH)
    assert metres[1, 3] == pytest.approx(0.7)
    assert read_depth(stream, head, frames[1])[0, 0] == pytest.approx(0.001)


def test_raw_depth_is_read_without_decompression() -> None:
    depth = np.full((HEIGHT, WIDTH), 1500, dtype=np.uint16)
    stream = io.BytesIO(
        header(depth_compression=0)
        + frame(1.0, b"c", depth, False)
        + frame(1.0, b"c", depth, False)
    )
    head = read_header(stream)
    frames = index_frames(stream, head)
    assert read_depth(stream, head, frames[0])[0, 0] == pytest.approx(1.5)


def test_an_unknown_version_or_a_short_file_is_refused() -> None:
    with pytest.raises(ValueError):
        read_header(io.BytesIO(header(version=3)))
    with pytest.raises(ValueError):
        read_header(io.BytesIO(header()[:30]))
