import base64
import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from openai import APIError, APIStatusError, OpenAI

from scenetiq.application.errors import ModelServiceError
from scenetiq.application.grounding.ports import GenerationResult, GenerationStats

_MODEL_ID = "qwen/qwen3-vl-8b-instruct"
_PROVIDER = {
    "require_parameters": True,
    "data_collection": "deny",
    "zdr": True,
    "quantizations": ["bf16"],
}
_CONCURRENT_REQUESTS = 8
_ATTEMPTS = 3
_JPEG_QUALITY = 95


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
        executor = ThreadPoolExecutor(min(_CONCURRENT_REQUESTS, len(contents)))
        try:
            replies = list(executor.map(lambda c: self._reply(c, schema, max_new_tokens), contents))
        finally:
            executor.shutdown(cancel_futures=True)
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
        for _ in range(_ATTEMPTS):
            reply = self._request(messages, schema, max_new_tokens)
            if reply is not None:
                return reply
        raise ModelServiceError("the model service returned no reply")

    def _request(self, messages: Any, schema: dict[str, Any], max_new_tokens: int) -> _Reply | None:
        try:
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
        except APIStatusError as exc:
            raise ModelServiceError(
                f"the model service refused the request (HTTP {exc.status_code})"
            ) from None
        except APIError as exc:
            raise ModelServiceError(
                f"the model service could not be reached ({type(exc).__name__})"
            ) from None
        if not completion.choices:
            return None
        choice = completion.choices[0]
        if (choice.model_extra or {}).get("error") or not choice.message.content:
            return None
        usage = completion.usage
        if usage is None:
            return _Reply(choice.message.content, 0, 0, 0.0)
        cost = (usage.model_extra or {}).get("cost") or 0.0
        return _Reply(
            choice.message.content, usage.prompt_tokens, usage.completion_tokens, float(cost)
        )


def _content_part(part: dict[str, Any]) -> dict[str, Any]:
    if part["type"] != "image":
        return part
    buffer = io.BytesIO()
    part["image"].convert("RGB").save(buffer, "JPEG", quality=_JPEG_QUALITY, subsampling=0)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}
