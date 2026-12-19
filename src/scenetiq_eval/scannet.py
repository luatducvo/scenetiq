from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

PLY_TYPES = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int16": "<i2",
    "uint16": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "int32": "<i4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}
HEADER_END = b"end_header\n"


def parse_ply(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    end = data.index(HEADER_END) + len(HEADER_END)
    header = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("only binary little endian PLY files are supported")
    elements: list[tuple[str, int, list[list[str]]]] = []
    for line in header:
        words = line.split()
        if words[:1] == ["element"]:
            elements.append((words[1], int(words[2]), []))
        elif words[:1] == ["property"]:
            elements[-1][2].append(words[1:])
    offset = end
    vertices = colors = faces = None
    for name, count, properties in elements:
        if name == "vertex":
            dtype = np.dtype([(p[1], PLY_TYPES[p[0]]) for p in properties])
            vertex = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
            offset += count * dtype.itemsize
            vertices = np.stack([vertex[a] for a in "xyz"], axis=1).astype(np.float64)
            colors = np.stack([vertex[a] for a in ("red", "green", "blue")], axis=1).astype(
                np.uint8
            )
        elif name == "face":
            if len(properties) != 1 or properties[0][0] != "list":
                raise ValueError("faces must be a single vertex index list")
            sizes, items = PLY_TYPES[properties[0][1]], PLY_TYPES[properties[0][2]]
            dtype = np.dtype([("n", sizes), ("v", items, (3,))])
            face = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
            offset += count * dtype.itemsize
            if not np.all(face["n"] == 3):
                raise ValueError("faces that are not triangles")
            faces = face["v"].astype(np.int32)
        else:
            raise ValueError(f"unexpected PLY element {name!r}")
    if vertices is None or colors is None or faces is None:
        raise ValueError("the PLY file has no vertices or faces")
    return vertices, colors, faces


def parse_axis_alignment(text: str) -> np.ndarray:
    found = re.search(r"axisAlignment\s*=\s*([^\n]+)", text)
    if found is None:
        return np.eye(4)
    values = [float(v) for v in found.group(1).split()]
    if len(values) != 16:
        raise ValueError(f"axisAlignment needs 16 numbers, got {len(values)}")
    return np.asarray(values, dtype=np.float64).reshape(4, 4)


def apply_transform(points: npt.ArrayLike, matrix: npt.ArrayLike) -> np.ndarray:
    m = np.asarray(matrix, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ m[:3, :3].T + m[:3, 3]


def parse_label_map(text: str) -> dict[str, int]:
    lines = text.splitlines()
    header = lines[0].split("\t")
    for column in ("raw_category", "nyu40id"):
        if column not in header:
            raise ValueError(f"the label map has no {column!r} column")
    name_at, id_at = header.index("raw_category"), header.index("nyu40id")
    labels: dict[str, int] = {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) <= max(name_at, id_at):
            continue
        if cells[name_at] not in labels:
            labels[cells[name_at]] = int(cells[id_at]) if cells[id_at].strip() else 0
    return labels


def vertex_instances(
    segment_of_vertex: Sequence[int], groups: Sequence[dict]
) -> tuple[np.ndarray, dict[int, str]]:
    segments = np.asarray(segment_of_vertex, dtype=np.int64)
    owner = np.full(int(segments.max()) + 1 if len(segments) else 0, -1, dtype=np.int64)
    labels: dict[int, str] = {}
    for group in groups:
        object_id = int(group["objectId"])
        labels[object_id] = str(group["label"])
        for segment in group["segments"]:
            if 0 <= segment < len(owner):
                owner[segment] = object_id
    return owner[segments].astype(np.int32), labels
