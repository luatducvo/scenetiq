from typing import Any

import numpy as np
from openai import OpenAI

from scenetiq.domain.arrays import FloatArray
from scenetiq.infrastructure.models.jpeg_data_url import jpeg_data_url
from scenetiq.infrastructure.models.openrouter_client import (
    PRIVATE_ROUTING,
    run_concurrently,
    usable_reply,
)

_TEXT_MODEL_ID = "qwen/qwen3-embedding-8b"
_QUERY_INSTRUCTION = (
    "Given a description of an object in a scene, retrieve the caption of that object"
)
_TEXT_BATCH_SIZE = 64
_TEXT_OPTIONS = {"provider": {**PRIVATE_ROUTING, "quantizations": ["bf16"]}}

_IMAGE_TEXT_MODEL_ID = "cohere/embed-5-pro"
_IMAGE_BATCH_SIZE = 16
_IMAGE_MAX_SIDE = 512

_CONCURRENT_REQUESTS = 16


class OpenRouterCaptionEmbedder:
    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def encode_documents(self, texts: list[str]) -> FloatArray:
        return _embed_batches(self._client, _TEXT_MODEL_ID, texts, _TEXT_BATCH_SIZE, _TEXT_OPTIONS)

    def encode_query(self, text: str) -> FloatArray:
        prompt = f"Instruct: {_QUERY_INSTRUCTION}\nQuery:{text.strip()}"
        return _embed(self._client, _TEXT_MODEL_ID, [prompt], _TEXT_OPTIONS)[0]


class OpenRouterImageTextEmbedder:
    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def encode_images(self, images: list[Any]) -> FloatArray:
        inputs = [
            {"content": [{"type": "image_url", "image_url": {"url": jpeg_data_url(_fitted(i))}}]}
            for i in images
        ]
        return _embed_batches(
            self._client,
            _IMAGE_TEXT_MODEL_ID,
            inputs,
            _IMAGE_BATCH_SIZE,
            {"provider": PRIVATE_ROUTING, "input_type": "search_document"},
        )

    def encode_text(self, text: str) -> FloatArray:
        return _embed(
            self._client,
            _IMAGE_TEXT_MODEL_ID,
            [text.strip()],
            {"provider": PRIVATE_ROUTING, "input_type": "search_query"},
        )[0]


def _fitted(image: Any) -> Any:
    scale = _IMAGE_MAX_SIDE / max(image.size)
    if scale >= 1.0:
        return image
    return image.resize([max(1, round(side * scale)) for side in image.size])


def _embed_batches(
    client: OpenAI, model: str, inputs: list[Any], batch_size: int, options: dict[str, Any]
) -> FloatArray:
    if not inputs:
        return np.zeros((0, 0), dtype=np.float32)
    batches = [inputs[i : i + batch_size] for i in range(0, len(inputs), batch_size)]
    return np.concatenate(
        run_concurrently(
            lambda batch: _embed(client, model, batch, options), batches, _CONCURRENT_REQUESTS
        )
    )


def _embed(client: OpenAI, model: str, inputs: list[Any], options: dict[str, Any]) -> FloatArray:
    def request() -> FloatArray | None:
        reply = client.embeddings.create(
            model=model,
            input=inputs,
            encoding_format="float",
            extra_body=options,
        )
        if len(reply.data or []) != len(inputs):
            return None
        ordered = sorted(reply.data, key=lambda item: item.index)
        vectors = np.asarray([item.embedding for item in ordered], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    return usable_reply(request)
