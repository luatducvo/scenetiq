import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import httpx2
from openai import OpenAI

from scenetiq.infrastructure.models.openrouter_client import openrouter_client
from scenetiq.infrastructure.models.openrouter_generator import OpenRouterGenerator


def completion(text: str | None, **choice: Any) -> dict[str, Any]:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen/qwen3-vl-8b-instruct",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
                **choice,
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "cost": 0.0005,
        },
    }


def embeddings(*vectors: list[float]) -> dict[str, Any]:
    return {
        "object": "list",
        "model": "embedder",
        "data": [
            {"object": "embedding", "index": i, "embedding": vector}
            for i, vector in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@contextmanager
def served_client(
    answer: Callable[[dict[str, Any]], httpx2.Response],
) -> Generator[tuple[OpenAI, list[httpx2.Request]]]:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return answer(json.loads(request.content))

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http_client:
        yield openrouter_client("test-key", http_client).with_options(max_retries=0), requests


@contextmanager
def served_generator(
    answer: Callable[[dict[str, Any]], httpx2.Response],
) -> Generator[tuple[OpenRouterGenerator, list[httpx2.Request]]]:
    with served_client(answer) as (client, requests):
        yield OpenRouterGenerator(client), requests
