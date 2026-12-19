import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import httpx2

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


@contextmanager
def served_generator(
    answer: Callable[[dict[str, Any]], httpx2.Response],
) -> Generator[tuple[OpenRouterGenerator, list[httpx2.Request]]]:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return answer(json.loads(request.content))

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http_client:
        client = openrouter_client("test-key", http_client).with_options(max_retries=0)
        yield OpenRouterGenerator(client), requests
