import numpy as np

from scenetiq.domain.instances import build_instances
from scenetiq.domain.scene import Aspect, Caption, EmbeddedCaption
from tests.support.factories import vector


def test_build_instances_groups_points_by_id() -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [2.0, 4.0, 6.0], [10.0, 10.0, 10.0], [99.0, 99.0, 99.0]],
        dtype=np.float32,
    )
    instance_ids = np.array([0, 0, 1, -1], dtype=np.int32)
    embedding = vector(1.0, 0.0)
    caption = Caption("cup", identity="A cup.")
    identity = vector(0.0, 1.0)

    first, second = build_instances(
        points,
        instance_ids,
        {0: embedding},
        {1: EmbeddedCaption(caption, {Aspect.IDENTITY: identity})},
    )

    assert first.instance_id == 0
    np.testing.assert_allclose(first.centroid, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(first.bbox_min, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(first.bbox_max, [2.0, 4.0, 6.0])
    assert first.centroid.dtype == np.float32
    assert first.embedding is embedding
    assert first.caption is None
    assert first.caption_embeddings == {}

    assert second.instance_id == 1
    assert second.embedding is None
    assert second.caption == caption
    assert second.caption_embeddings == {Aspect.IDENTITY: identity}


def test_build_instances_without_instances() -> None:
    points = np.zeros((2, 3), dtype=np.float32)
    assert build_instances(points, np.array([-1, -1], dtype=np.int32), {}, {}) == []
