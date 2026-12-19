import base64
import io
import json

import httpx2
import numpy as np
import pytest
from PIL import Image

from scenetiq.application.errors import ModelServiceError
from scenetiq.infrastructure.models.openrouter_embedders import (
    OpenRouterCaptionEmbedder,
    OpenRouterImageTextEmbedder,
)
from tests.support.openrouter import embeddings, served_client


def test_a_caption_is_sent_plain_and_a_query_with_its_instruction() -> None:
    with served_client(lambda _: httpx2.Response(200, json=embeddings([3.0, 4.0]))) as (
        client,
        requests,
    ):
        embedder = OpenRouterCaptionEmbedder(client)
        documents = embedder.encode_documents(["A chair."])
        query = embedder.encode_query(" red chair ")
    np.testing.assert_allclose(documents, [[0.6, 0.8]], rtol=1e-6)
    np.testing.assert_allclose(query, [0.6, 0.8], rtol=1e-6)
    first, second = (json.loads(r.content) for r in requests)
    assert str(requests[0].url) == "https://openrouter.ai/api/v1/embeddings"
    assert first["model"] == second["model"] == "qwen/qwen3-embedding-8b"
    assert first["input"] == ["A chair."]
    assert second["input"][0].startswith("Instruct: ")
    assert second["input"][0].endswith("\nQuery:red chair")
    assert first["provider"] == second["provider"]
    assert first["provider"] == {
        "data_collection": "deny",
        "zdr": True,
        "quantizations": ["bf16"],
    }


def test_images_are_documents_and_text_is_a_query() -> None:
    with served_client(lambda _: httpx2.Response(200, json=embeddings([0.0, 2.0]))) as (
        client,
        requests,
    ):
        embedder = OpenRouterImageTextEmbedder(client)
        images = embedder.encode_images([Image.new("RGB", (1024, 256))])
        text = embedder.encode_text("red chair")
    np.testing.assert_allclose(images, [[0.0, 1.0]])
    np.testing.assert_allclose(text, [0.0, 1.0])
    first, second = (json.loads(r.content) for r in requests)
    assert (first["input_type"], second["input_type"]) == ("search_document", "search_query")
    assert second["input"] == ["red chair"]
    assert first["provider"] == second["provider"] == {"data_collection": "deny", "zdr": True}
    data = first["input"][0]["content"][0]["image_url"]["url"].split(",", 1)[1]
    assert Image.open(io.BytesIO(base64.b64decode(data))).size == (512, 128)


def test_vectors_follow_their_index() -> None:
    reply = embeddings([1.0, 0.0], [0.0, 1.0])
    reply["data"].reverse()
    with served_client(lambda _: httpx2.Response(200, json=reply)) as (client, _):
        vectors = OpenRouterCaptionEmbedder(client).encode_documents(["a", "b"])
    np.testing.assert_allclose(vectors, [[1.0, 0.0], [0.0, 1.0]])


def test_a_reply_with_missing_vectors_fails() -> None:
    with (
        served_client(lambda _: httpx2.Response(200, json=embeddings([1.0]))) as (
            client,
            requests,
        ),
        pytest.raises(ModelServiceError, match="returned no reply"),
    ):
        OpenRouterCaptionEmbedder(client).encode_documents(["a", "b"])
    assert len(requests) == 3


def test_nothing_to_embed_sends_no_request() -> None:
    with served_client(lambda _: httpx2.Response(500)) as (client, requests):
        assert len(OpenRouterImageTextEmbedder(client).encode_images([])) == 0
    assert requests == []
