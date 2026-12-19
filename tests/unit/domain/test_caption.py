import numpy as np
import pytest

from scenetiq.domain.instance import Aspect, Caption, Instance


def test_caption_descriptions_skip_empty_aspects() -> None:
    caption = Caption("mug", identity="A mug.", use="Holds coffee.")
    assert caption.descriptions() == {Aspect.IDENTITY: "A mug.", Aspect.USE: "Holds coffee."}
    assert caption.description(Aspect.MATERIAL) == ""


def test_instance_needs_caption_embeddings() -> None:
    corner = np.zeros(3, dtype=np.float32)
    with pytest.raises(ValueError, match="has no Caption embeddings"):
        Instance(7, corner, corner, corner, Caption("mug"), {})
