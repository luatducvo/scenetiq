from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import httpx2
from openai import APIError, APIStatusError, OpenAI

from scenetiq.application.errors import ModelServiceError

PRIVATE_ROUTING = {"data_collection": "deny", "zdr": True}

_BASE_URL = "https://openrouter.ai/api/v1"
_TIMEOUT_SECONDS = 120.0
_MAX_RETRIES = 4
_ATTEMPTS = 3
_CONCURRENT_REQUESTS = 8


def openrouter_client(api_key: str, http_client: httpx2.Client | None = None) -> OpenAI:
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY must be set")
    return OpenAI(
        base_url=_BASE_URL,
        api_key=api_key,
        timeout=_TIMEOUT_SECONDS,
        max_retries=_MAX_RETRIES,
        http_client=http_client,
    )


def usable_reply[T](request: Callable[[], T | None]) -> T:
    for _ in range(_ATTEMPTS):
        try:
            reply = request()
        except APIStatusError as exc:
            raise ModelServiceError(
                f"the model service refused the request (HTTP {exc.status_code})"
            ) from None
        except APIError as exc:
            raise ModelServiceError(
                f"the model service could not be reached ({type(exc).__name__})"
            ) from None
        if reply is not None:
            return reply
    raise ModelServiceError("the model service returned no reply")


def run_concurrently[T, R](function: Callable[[T], R], items: Sequence[T]) -> list[R]:
    if len(items) < 2:
        return [function(item) for item in items]
    executor = ThreadPoolExecutor(min(_CONCURRENT_REQUESTS, len(items)))
    try:
        return list(executor.map(function, items))
    finally:
        executor.shutdown(cancel_futures=True)
