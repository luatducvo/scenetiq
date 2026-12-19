import httpx2
from openai import OpenAI

_BASE_URL = "https://openrouter.ai/api/v1"
_TIMEOUT_SECONDS = 120.0
_MAX_RETRIES = 4


def openrouter_client(api_key: str, http_client: httpx2.Client | None = None) -> OpenAI:
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY must be set to use OpenRouter")
    return OpenAI(
        base_url=_BASE_URL,
        api_key=api_key,
        timeout=_TIMEOUT_SECONDS,
        max_retries=_MAX_RETRIES,
        http_client=http_client,
    )
