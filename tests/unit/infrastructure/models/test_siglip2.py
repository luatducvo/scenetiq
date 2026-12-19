import pytest

from scenetiq.infrastructure.models.siglip2 import siglip_query_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (" Red Chair ", "this is a photo of red chair."),
        ("a big old wooden chair", "a big old wooden chair"),
        ("", ""),
    ],
)
def test_siglip_query_text(text: str, expected: str) -> None:
    assert siglip_query_text(text) == expected
