import numpy as np
import pytest

from scenetiq.domain.scene import Aspect, Caption
from scenetiq.query.ranking import (
    MissingEmbeddingsError,
    _tokenize_label,
    best_description,
    is_semantic_match,
    run_query,
    standardize,
)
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


def test_tokenize_label_drops_stopwords_and_adds_stems() -> None:
    assert _tokenize_label("The red chairs and a boxes") == {
        "red",
        "chairs",
        "chair",
        "boxes",
        "box",
    }


def test_semantic_match_by_name_and_synonyms() -> None:
    chair = make_instance(1, caption=Caption("office chair", synonyms=("desk seat",)))
    assert is_semantic_match("chairs", chair, 0.0)
    assert is_semantic_match("seat", chair, 0.0)
    assert not is_semantic_match("table", chair, 0.0)


def test_semantic_match_by_description_of_the_asked_aspects() -> None:
    lamp = make_instance(1, caption=Caption("lamp", material="Made of brass."))
    assert is_semantic_match("brass", lamp, 0.0)
    assert not is_semantic_match("brass", lamp, 0.0, aspects=(Aspect.USE,))
    assert is_semantic_match("brass", lamp, 0.5, aspects=(Aspect.USE,))


def test_semantic_match_by_a_confident_caption_score() -> None:
    plain = make_instance(1)
    assert is_semantic_match("chair", plain, 0.4)
    assert not is_semantic_match("chair", plain, 0.2)


def test_semantic_match_of_a_phrase_without_words() -> None:
    assert is_semantic_match("the", make_instance(1, caption=Caption("lamp")), 0.0)


def test_run_query_without_instances() -> None:
    assert run_query([], X, X, top_k=5, score_ratio=None) == []


def test_run_query_needs_embeddings() -> None:
    with pytest.raises(MissingEmbeddingsError):
        run_query([make_instance(1)], X, X, top_k=5, score_ratio=None)


def test_run_query_ranks_by_image_similarity() -> None:
    instances = [make_instance(0, embedding=Y), make_instance(1, embedding=X)]
    instances.append(make_instance(2, embedding=XY))
    matches = run_query(instances, X, Z, top_k=None, score_ratio=None)
    assert [m.instance_id for m in matches] == [1, 2, 0]
    assert matches[0].score == pytest.approx(1.0)
    assert matches[0].image_score == pytest.approx(1.0)
    assert matches[0].caption_score == pytest.approx(0.0)


def test_run_query_cuts_by_top_k_and_score_ratio() -> None:
    instances = [
        make_instance(0, embedding=X),
        make_instance(1, embedding=XY),
        make_instance(2, embedding=Y),
    ]
    assert len(run_query(instances, X, X, top_k=2, score_ratio=None)) == 2
    assert [m.instance_id for m in run_query(instances, X, X, top_k=None, score_ratio=0.5)] == [0]


def test_run_query_breaks_ties_by_instance_id() -> None:
    instances = [make_instance(5, embedding=X), make_instance(3, embedding=X)]
    matches = run_query(instances, X, X, top_k=None, score_ratio=None)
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
    matches = run_query(instances, X, X, top_k=None, score_ratio=None)
    assert [m.instance_id for m in matches] == [1, 0]
    assert matches[0].caption_score == pytest.approx(1.0)
    assert matches[0].caption_aspect is Aspect.IDENTITY


def test_run_query_keeps_only_instances_whose_caption_fits_the_phrase() -> None:
    instances = [
        make_instance(0, embedding=Y, caption=Caption("chair")),
        make_instance(1, embedding=X, caption=Caption("table")),
    ]
    matches = run_query(instances, X, Z, top_k=None, score_ratio=None, phrase="chair")
    assert [m.instance_id for m in matches] == [0]
    assert run_query(instances, X, Z, top_k=None, score_ratio=None, phrase="sofa") == []
