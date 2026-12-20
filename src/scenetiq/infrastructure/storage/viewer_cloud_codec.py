from __future__ import annotations

import gzip
import struct

import numpy as np

from scenetiq.domain.arrays import FloatArray

_HEADER = struct.Struct("<I4f")

_MAX_CELL = 65535

_GZIP_LEVEL = 6


def encode_viewer_cloud(points: FloatArray, colors: np.ndarray, instance_ids: np.ndarray) -> bytes:
    origin, step = _grid(points)
    cells = np.rint((points.astype(np.float64) - origin) / step).clip(0, _MAX_CELL)
    moves = np.diff(cells.astype(np.int64), axis=0, prepend=0).astype(np.uint16)
    color_moves = np.diff(colors.astype(np.int16), axis=0, prepend=0).astype(np.uint8)
    body = b"".join(
        (
            _HEADER.pack(len(points), *origin.tolist(), step),
            instance_ids.astype("<i4").tobytes(),
            (moves >> 8).astype(np.uint8).T.tobytes(),
            (moves & 0xFF).astype(np.uint8).T.tobytes(),
            color_moves.T.tobytes(),
        )
    )
    return gzip.compress(body, _GZIP_LEVEL, mtime=0)


def _grid(points: FloatArray) -> tuple[np.ndarray, float]:
    if not len(points):
        return np.zeros(3), 1.0
    origin = points.min(axis=0).astype(np.float64)
    extent = float((points.max(axis=0) - origin).max())
    step = float(np.float32(extent / _MAX_CELL))
    return origin, step if step > 0.0 else 1.0
