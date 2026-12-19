from typing import Any

import httpx2
import pytest

from scenetiq.application.errors import ModelServiceError
from tests.support.openrouter import completion, served_generator


def question(number: int) -> list[dict[str, Any]]:
    return [{"type": "text", "text": f"question {number}"}]


def echo(body: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=completion(body["messages"][0]["content"][0]["text"]))


def test_many_requests_keep_their_order_and_add_up_their_usage() -> None:
    with served_generator(echo) as (generator, requests):
        result = generator.generate_many([question(i) for i in range(20)], {}, 16)
    assert result.replies == [f"question {i}" for i in range(20)]
    assert len(requests) == 20
    stats = result.stats
    assert (stats.replies, stats.prompt_tokens, stats.new_tokens) == (20, 2000, 200)
    assert stats.cost_usd == pytest.approx(0.01)
    assert "0.0100 USD" in stats.summary()


def test_one_refused_request_fails_the_batch() -> None:
    def refuse_one(body: dict[str, Any]) -> httpx2.Response:
        if body["messages"][0]["content"][0]["text"] == "question 3":
            return httpx2.Response(402, json={"error": {"code": 402, "message": "no credits"}})
        return echo(body)

    with (
        served_generator(refuse_one) as (generator, _),
        pytest.raises(ModelServiceError, match="HTTP 402"),
    ):
        generator.generate_many([question(i) for i in range(8)], {}, 16)
