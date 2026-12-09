import numpy as np
import pytest

from scenetiq.domain.instances import build_instances, median_color
from scenetiq.domain.scene import Aspect, Caption, EmbeddedCaption
from tests.support.factories import vector


def captioned(name: str) -> EmbeddedCaption:
    return EmbeddedCaption(
        Caption(name, identity=f"A {name}."), {Aspect.IDENTITY: vector(0.0, 1.0)}
    )


def test_build_instances_groups_points_by_id() -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [2.0, 4.0, 6.0], [10.0, 10.0, 10.0], [99.0, 99.0, 99.0]],
        dtype=np.float32,
    )
    instance_ids = np.array([0, 0, 1, -1], dtype=np.int32)
    embedding = vector(1.0, 0.0)
    cup, lamp = captioned("cup"), captioned("lamp")

    first, second = build_instances(points, instance_ids, {0: embedding}, {0: cup, 1: lamp})

    assert first.instance_id == 0
    np.testing.assert_allclose(first.centroid, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(first.bbox_min, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(first.bbox_max, [2.0, 4.0, 6.0])
    assert first.centroid.dtype == np.float32
    assert first.embedding is embedding
    assert first.caption == cup.caption
    assert first.caption_embeddings == cup.embeddings

    assert second.instance_id == 1
    assert second.embedding is None
    assert second.caption == lamp.caption


def test_build_instances_refuses_an_instance_without_a_caption() -> None:
    points = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Instance 1 has no Caption"):
        build_instances(points, np.array([0, 1], dtype=np.int32), {}, {0: captioned("cup")})


def test_build_instances_without_instances() -> None:
    points = np.zeros((2, 3), dtype=np.float32)
    assert build_instances(points, np.array([-1, -1], dtype=np.int32), {}, {}) == []


def test_median_colour_of_an_instance() -> None:
    colors = np.array([[10, 20, 30], [12, 22, 32], [200, 200, 200]], np.uint8)
    assert median_color(colors) == (12, 22, 32)
    assert median_color(np.zeros((0, 3), np.uint8)) is None
