import struct

import numpy as np


def decode_viewer_cloud(body: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count, x, y, z, step = struct.unpack_from("<I4f", body)
    ids = np.frombuffer(body, dtype="<i4", count=count, offset=20)
    planes = np.frombuffer(body, dtype=np.uint8, offset=20 + 4 * count).reshape(3, 3, count)
    moves = planes[0].astype(np.int64) * 256 + planes[1]
    cells = np.cumsum(moves, axis=1) % 65536
    colors = np.cumsum(planes[2].astype(np.int64), axis=1) % 256
    return cells.T * step + np.array([x, y, z]), colors.T, ids
