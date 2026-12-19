import pytest

from scenetiq.application.grounding.query.attribute_scoring import (
    PhraseAttributes,
    attribute_factors,
    color_likelihoods,
    phrase_attributes,
)
from tests.support.factories import make_instance


def test_reads_colour_and_measure_words_from_a_phrase() -> None:
    assert phrase_attributes("large grey wooden box") == PhraseAttributes(("gray",), ("large",))
    assert phrase_attributes("chair") == PhraseAttributes()
    assert not phrase_attributes("chair")


def test_a_colour_word_that_names_the_kind_is_not_a_colour() -> None:
    assert phrase_attributes("orange", ("orange",)).colors == ()


def test_colour_likelihoods_favour_the_nearest_palette_colour() -> None:
    red = color_likelihoods((200, 30, 30))
    assert max(red, key=red.__getitem__) == "red"
    assert sum(red.values()) == pytest.approx(1.0)
    dark = color_likelihoods((20, 20, 20))
    assert max(dark, key=dark.__getitem__) == "black"


def test_colour_factors_prefer_instances_of_the_asked_colour() -> None:
    red, blue = make_instance(1), make_instance(2)
    red.color, blue.color = (200, 30, 30), (40, 70, 200)
    factors = attribute_factors(PhraseAttributes(("blue",)), [red, blue])
    assert factors[2] == pytest.approx(1.0)
    assert factors[1] < 0.6


def test_measure_factors_rank_the_boxes() -> None:
    small = make_instance(1, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    big = make_instance(2, (0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    large = attribute_factors(PhraseAttributes((), ("large",)), [small, big])
    assert large == {1: pytest.approx(0.5), 2: pytest.approx(1.0)}
    tiny = attribute_factors(PhraseAttributes((), ("small",)), [small, big])
    assert tiny == {1: pytest.approx(1.0), 2: pytest.approx(0.5)}


def test_no_attributes_give_no_factors() -> None:
    assert attribute_factors(PhraseAttributes(), [make_instance(1)]) == {}
