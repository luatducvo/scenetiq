import pytest

from scenetiq.domain.scene import Aspect, Caption
from tests.support.factories import make_instance, vector


def test_caption_descriptions_skip_empty_aspects() -> None:
    caption = Caption("mug", identity="A mug.", use="Holds coffee.")
    assert caption.descriptions() == {Aspect.IDENTITY: "A mug.", Aspect.USE: "Holds coffee."}
    assert caption.description(Aspect.MATERIAL) == ""


def test_instance_needs_a_caption_for_caption_embeddings() -> None:
    with pytest.raises(ValueError, match="has Caption embeddings but no Caption"):
        make_instance(7, caption_embeddings={Aspect.IDENTITY: vector(1.0, 0.0)})
