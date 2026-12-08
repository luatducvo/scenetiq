import struct

import numpy as np
import pytest

from scenetiq.evaluation.scannet import (
    apply_transform,
    parse_axis_alignment,
    parse_label_map,
    parse_ply,
    vertex_instances,
)


def ply_bytes() -> bytes:
    text = (
        "ply\nformat binary_little_endian 1.0\ncomment x\n"
        "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
        "element face 2\nproperty list uchar int vertex_indices\nend_header\n"
    )
    body = b""
    for i in range(4):
        body += struct.pack("<fffBBBB", i, 2 * i, 3 * i, 10 * i, 20, 30, 255)
    for face in ((0, 1, 2), (1, 2, 3)):
        body += struct.pack("<Biii", 3, *face)
    return text.encode("ascii") + body


def test_parse_ply_reads_vertices_colors_and_triangles() -> None:
    vertices, colors, triangles = parse_ply(ply_bytes())
    assert vertices.shape == (4, 3)
    assert vertices[3].tolist() == [3.0, 6.0, 9.0]
    assert colors[2].tolist() == [20, 20, 30]
    assert triangles.tolist() == [[0, 1, 2], [1, 2, 3]]


def test_parse_ply_refuses_big_endian() -> None:
    data = ply_bytes().replace(b"binary_little_endian", b"binary_big_endian")
    with pytest.raises(ValueError):
        parse_ply(data)


def test_axis_alignment_is_read_and_applied() -> None:
    text = "axisAlignment = 0 -1 0 1 1 0 0 2 0 0 1 3 0 0 0 1 \ncolorWidth = 4\n"
    matrix = parse_axis_alignment(text)
    assert matrix.shape == (4, 4)
    moved = apply_transform([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], matrix)
    assert moved.tolist() == [[1.0, 3.0, 3.0], [0.0, 2.0, 3.0]]
    assert np.array_equal(parse_axis_alignment("colorWidth = 4"), np.eye(4))
    with pytest.raises(ValueError):
        parse_axis_alignment("axisAlignment = 1 2 3")


def test_label_map_reads_raw_category_to_nyu40_id() -> None:
    rows = ["id\traw_category\tcategory\tcount\tnyu40id", "1\twall\twall\t9\t1"]
    rows += ["2\tchair\tchair\t4\t5", "3\tghost\tghost\t1\t"]
    text = "\n".join(rows) + "\n"
    assert parse_label_map(text) == {"wall": 1, "chair": 5, "ghost": 0}
    with pytest.raises(ValueError):
        parse_label_map("id\tcategory\n1\twall\n")


def test_vertex_instances_follow_the_segment_groups() -> None:
    groups = [
        {"objectId": 0, "label": "chair", "segments": [2, 5]},
        {"objectId": 3, "label": "bed", "segments": [7]},
    ]
    instance, labels = vertex_instances([2, 2, 7, 1, 5, 9], groups)
    assert instance.tolist() == [0, 0, 3, -1, 0, -1]
    assert labels == {0: "chair", 3: "bed"}
