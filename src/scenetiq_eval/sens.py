from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np

COLOR_JPEG = 2
DEPTH_RAW = 0
DEPTH_ZLIB = 1
SENS_VERSION = 4


@dataclass(frozen=True)
class SensHeader:
    color_intrinsics: np.ndarray
    depth_intrinsics: np.ndarray
    color_compression: int
    depth_compression: int
    color_width: int
    color_height: int
    depth_width: int
    depth_height: int
    depth_shift: float
    frames: int


@dataclass(frozen=True)
class SensFrame:
    index: int
    cam_to_world: np.ndarray
    color_offset: int
    color_size: int
    depth_offset: int
    depth_size: int


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("the .sens file ends early")
    return data


def _matrix(stream: BinaryIO) -> np.ndarray:
    return np.frombuffer(_read(stream, 64), dtype="<f4").reshape(4, 4).astype(np.float64)


def read_header(stream: BinaryIO) -> SensHeader:
    (version,) = struct.unpack("<I", _read(stream, 4))
    if version != SENS_VERSION:
        raise ValueError(f"unsupported .sens version {version}")
    (name_length,) = struct.unpack("<Q", _read(stream, 8))
    _read(stream, name_length)
    color_intrinsics = _matrix(stream)
    _matrix(stream)
    depth_intrinsics = _matrix(stream)
    _matrix(stream)
    color_compression, depth_compression = struct.unpack("<ii", _read(stream, 8))
    color_width, color_height, depth_width, depth_height = struct.unpack("<IIII", _read(stream, 16))
    (depth_shift,) = struct.unpack("<f", _read(stream, 4))
    (frames,) = struct.unpack("<Q", _read(stream, 8))
    return SensHeader(
        color_intrinsics=color_intrinsics,
        depth_intrinsics=depth_intrinsics,
        color_compression=color_compression,
        depth_compression=depth_compression,
        color_width=color_width,
        color_height=color_height,
        depth_width=depth_width,
        depth_height=depth_height,
        depth_shift=float(depth_shift),
        frames=int(frames),
    )


def index_frames(stream: BinaryIO, header: SensHeader) -> list[SensFrame]:
    frames = []
    for index in range(header.frames):
        pose = _matrix(stream)
        _read(stream, 16)
        color_size, depth_size = struct.unpack("<QQ", _read(stream, 16))
        color_offset = stream.tell()
        depth_offset = color_offset + color_size
        stream.seek(depth_offset + depth_size)
        frames.append(SensFrame(index, pose, color_offset, color_size, depth_offset, depth_size))
    return frames


def read_color(stream: BinaryIO, header: SensHeader, frame: SensFrame) -> bytes:
    if header.color_compression != COLOR_JPEG:
        raise ValueError(f"colour compression {header.color_compression} is not JPEG")
    stream.seek(frame.color_offset)
    return _read(stream, frame.color_size)


def read_depth(stream: BinaryIO, header: SensHeader, frame: SensFrame) -> np.ndarray:
    stream.seek(frame.depth_offset)
    data = _read(stream, frame.depth_size)
    if header.depth_compression == DEPTH_ZLIB:
        data = zlib.decompress(data)
    elif header.depth_compression != DEPTH_RAW:
        raise ValueError(f"depth compression {header.depth_compression} is not supported")
    raw = np.frombuffer(data, dtype="<u2").reshape(header.depth_height, header.depth_width)
    return raw.astype(np.float32) / header.depth_shift
