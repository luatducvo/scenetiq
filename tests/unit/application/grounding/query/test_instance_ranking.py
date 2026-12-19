import numpy as np
import pytest

from scenetiq.application.errors import MissingEmbeddingsError
from scenetiq.application.grounding.query.instance_ranking import (
    best_description,
    rank_instances,
    standardize,
)
from scenetiq.domain.instance import Aspect, Caption
from tests.support.factories import make_instance, vector

X = vector(1.0, 0.0, 0.0)
Y = vector(0.0, 1.0, 0.0)
XY = vector(1.0, 1.0, 0.0)
Z = vector(0.0, 0.0, 1.0)


def test_standardize_empty_and_constant_values() -> None:
    assert standardize([]) == []
    assert standardize([2.0, 2.0, 2.0]) == [0.0, 0.0, 0.0]


def test_standardize_centres_and_scales() -> None:
    result = np.asarray(standardize([1.0, 2.0, 3.0]))
    assert result.mean() == pytest.approx(0.0)
    assert result.std() == pytest.approx(1.0)
    assert result[0] < result[1] < result[2]


def test_best_description_prefers_the_asked_aspects() -> None:
    embeddings = {Aspect.IDENTITY: X, Aspect.USE: Y}
    assert best_description(embeddings, Y) == (pytest.approx(1.0), Aspect.USE)
    assert best_description(embeddings, Y, (Aspect.IDENTITY,)) == (
        pytest.approx(0.0),
        Aspect.IDENTITY,
    )


def test_best_description_falls_back_to_every_aspect() -> None:
    embeddings = {Aspect.IDENTITY: X, Aspect.USE: Y}
    assert best_description(embeddings, Y, (Aspect.MATERIAL,)) == (
        pytest.approx(1.0),
        Aspect.USE,
    )
    with pytest.raises(ValueError, match="no Caption embeddings"):
        best_description({}, Y)


def test_run_query_without_instances() -> None:
    assert rank_instances([], X, X, score_ratio=None) == []


def test_run_query_needs_embeddings() -> None:
    with pytest.raises(MissingEmbeddingsError):
        rank_instances([make_instance(1)], X, X, score_ratio=None)


def test_run_query_refuses_a_scene_of_other_embedding_models() -> None:
    longer = np.ones(len(X) + 1, dtype=np.float32)
    instances = [make_instance(0, embedding=X)]
    for image_query, caption_query in ((longer, X), (X, longer)):
        with pytest.raises(MissingEmbeddingsError, match="other embedding models"):
            rank_instances(instances, image_query, caption_query, score_ratio=None)


def test_run_query_ranks_by_image_similarity() -> None:
    instances = [make_instance(0, embedding=Y), make_instance(1, embedding=X)]
    instances.append(make_instance(2, embedding=XY))
    matches = rank_instances(instances, X, Z, score_ratio=None)
    assert [m.instance_id for m in matches] == [1, 2, 0]
    assert matches[0].score == pytest.approx(1.0)
    assert matches[0].image_score == pytest.approx(1.0)
    assert matches[0].caption_score == pytest.approx(0.0)


def test_run_query_cuts_by_score_ratio() -> None:
    instances = [
        make_instance(0, embedding=X),
        make_instance(1, embedding=XY),
        make_instance(2, embedding=Y),
    ]
    assert [m.instance_id for m in rank_instances(instances, X, X, score_ratio=0.8)] == [0]
    assert [m.instance_id for m in rank_instances(instances, X, X, score_ratio=0.5)] == [
        0,
        1,
    ]


def test_run_query_breaks_ties_by_instance_id() -> None:
    instances = [make_instance(5, embedding=X), make_instance(3, embedding=X)]
    matches = rank_instances(instances, X, X, score_ratio=None)
    assert [m.instance_id for m in matches] == [3, 5]
    assert [m.score for m in matches] == [1.0, 1.0]


def test_run_query_fuses_the_caption_similarity() -> None:
    instances = [
        make_instance(
            0, embedding=X, caption=Caption("mug"), caption_embeddings={Aspect.IDENTITY: Y}
        ),
        make_instance(
            1, embedding=X, caption=Caption("cup"), caption_embeddings={Aspect.IDENTITY: X}
        ),
    ]
    matches = rank_instances(instances, X, X, score_ratio=None)
    assert [m.instance_id for m in matches] == [1, 0]
    assert matches[0].caption_score == pytest.approx(1.0)
    assert matches[0].caption_aspect is Aspect.IDENTITY


def test_run_query_scores_from_the_scene_floor_to_the_best_candidate() -> None:
    instances = [
        make_instance(0, embedding=X),
        make_instance(1, embedding=XY),
        make_instance(2, embedding=Y),
    ]
    scores = [m.score for m in rank_instances(instances, X, X, score_ratio=None)]
    assert scores == pytest.approx([1.0, np.sqrt(0.5), 0.0])


def test_run_query_keeps_only_allowed_instances() -> None:
    instances = [
        make_instance(0, embedding=X),
        make_instance(1, embedding=XY),
        make_instance(2, embedding=Y),
    ]
    matches = rank_instances(instances, X, X, None, allowed={1: 1.0, 2: 1.0})
    assert [m.instance_id for m in matches] == [1, 2]
    assert matches[0].score == pytest.approx(1.0)
    assert matches[1].score == pytest.approx(0.0)
    assert rank_instances(instances, X, X, None, allowed={}) == []


def test_run_query_scales_scores_by_the_label_factor() -> None:
    instances = [make_instance(0, embedding=X), make_instance(1, embedding=XY)]
    instances.append(make_instance(2, embedding=Y))
    matches = rank_instances(instances, X, X, None, allowed={0: 0.5, 1: 1.0})
    assert [m.instance_id for m in matches] == [1, 0]
    assert [m.score for m in matches] == pytest.approx([np.sqrt(0.5), 0.5])
