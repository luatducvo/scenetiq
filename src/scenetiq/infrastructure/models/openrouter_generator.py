import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from scenetiq.application.grounding.ports import GenerationResult, GenerationStats
from scenetiq.infrastructure.models.jpeg_data_url import jpeg_data_url
from scenetiq.infrastructure.models.openrouter_client import (
    PRIVATE_ROUTING,
    run_concurrently,
    usable_reply,
)

_MODEL_ID = "qwen/qwen3-vl-8b-instruct"
_PROVIDER = {**PRIVATE_ROUTING, "require_parameters": True, "quantizations": ["bf16"]}
_CONCURRENT_REQUESTS = 32


@dataclass(frozen=True)
class _Reply:
    text: str
    prompt_tokens: int
    new_tokens: int
    cost_usd: float


class OpenRouterGenerator:
    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str:
        return self._reply(content, schema, max_new_tokens).text

    def generate_many(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ) -> GenerationResult:
        if not contents:
            return GenerationResult([], GenerationStats())
        started = time.perf_counter()
        replies = run_concurrently(
            lambda c: self._reply(c, schema, max_new_tokens), contents, _CONCURRENT_REQUESTS
        )
        stats = GenerationStats(
            replies=len(replies),
            batches=1,
            prompt_tokens=sum(r.prompt_tokens for r in replies),
            new_tokens=sum(r.new_tokens for r in replies),
            seconds=time.perf_counter() - started,
            cost_usd=sum(r.cost_usd for r in replies),
        )
        return GenerationResult([r.text for r in replies], stats)

    def _reply(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> _Reply:
        messages: Any = [{"role": "user", "content": [_content_part(part) for part in content]}]
        return usable_reply(lambda: self._request(messages, schema, max_new_tokens))

    def _request(self, messages: Any, schema: dict[str, Any], max_new_tokens: int) -> _Reply | None:
        completion = self._client.chat.completions.create(
            model=_MODEL_ID,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0.0,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            },
            extra_body={"provider": _PROVIDER},
        )
        if not completion.choices:
            return None
        choice = completion.choices[0]
        text = choice.message.content
        if (choice.model_extra or {}).get("error") or not text:
            return None
        usage = completion.usage
        if usage is None:
            return _Reply(text, 0, 0, 0.0)
        cost = (usage.model_extra or {}).get("cost") or 0.0
        return _Reply(text, usage.prompt_tokens, usage.completion_tokens, float(cost))


def _content_part(part: dict[str, Any]) -> dict[str, Any]:
    if part["type"] != "image":
        return part
    return {"type": "image_url", "image_url": {"url": jpeg_data_url(part["image"])}}
