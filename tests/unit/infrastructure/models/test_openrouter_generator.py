import base64
import io
import json

import httpx2
import pytest
from PIL import Image

from scenetiq.application.errors import ModelServiceError
from scenetiq.infrastructure.models.openrouter_client import openrouter_client
from tests.support.openrouter import completion, served_generator

SCHEMA = {"type": "object", "properties": {"answer": {"enum": ["yes", "no"]}}}
TEXT = [{"type": "text", "text": "a private Query"}]


def test_a_request_forces_the_schema_and_keeps_the_data_private() -> None:
    with served_generator(lambda _: httpx2.Response(200, json=completion("{}"))) as (
        generator,
        requests,
    ):
        assert generator.generate(TEXT, SCHEMA, 16) == "{}"
    (request,) = requests
    body = json.loads(request.content)
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert body["model"] == "qwen/qwen3-vl-8b-instruct"
    assert (body["temperature"], body["max_tokens"]) == (0.0, 16)
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["provider"]["zdr"] is True
    assert body["provider"]["data_collection"] == "deny"
    assert body["provider"]["require_parameters"] is True
    assert body["messages"] == [{"role": "user", "content": TEXT}]


def test_images_are_sent_as_jpeg_data_in_their_order() -> None:
    content = [{"type": "image", "image": Image.new("RGB", (6, 4), (200, 20, 20))}, *TEXT]
    with served_generator(lambda _: httpx2.Response(200, json=completion("{}"))) as (
        generator,
        requests,
    ):
        generator.generate(content, SCHEMA, 16)
    image, text = json.loads(requests[0].content)["messages"][0]["content"]
    prefix, data = image["image_url"]["url"].split(",", 1)
    assert (image["type"], prefix) == ("image_url", "data:image/jpeg;base64")
    sent = Image.open(io.BytesIO(base64.b64decode(data)))
    assert (sent.format, sent.size) == ("JPEG", (6, 4))
    assert text == TEXT[0]


def test_a_refusal_names_the_status_but_not_the_reply() -> None:
    error = {"error": {"code": 403, "message": "flagged: a private Query"}}
    with (
        served_generator(lambda _: httpx2.Response(403, json=error)) as (generator, _),
        pytest.raises(ModelServiceError) as caught,
    ):
        generator.generate(TEXT, SCHEMA, 16)
    assert str(caught.value) == "the model service refused the request (HTTP 403)"
    assert caught.value.__suppress_context__


def test_an_unreachable_service_is_a_model_service_error() -> None:
    def fail(_: object) -> httpx2.Response:
        raise httpx2.ConnectError("no route")

    with (
        served_generator(fail) as (generator, _),
        pytest.raises(ModelServiceError, match="could not be reached"),
    ):
        generator.generate(TEXT, SCHEMA, 16)


@pytest.mark.parametrize(
    "failed",
    [
        {"error": {"code": 502, "message": "provider down"}},
        completion("part", error={"code": 502, "message": "provider down"}),
        completion(None),
    ],
)
def test_an_error_inside_an_accepted_reply_is_tried_again(failed: dict) -> None:
    replies = iter([failed, completion('{"answer": "yes"}')])
    with served_generator(lambda _: httpx2.Response(200, json=next(replies))) as (
        generator,
        requests,
    ):
        assert generator.generate(TEXT, SCHEMA, 16) == '{"answer": "yes"}'
    assert len(requests) == 2


def test_a_service_that_never_replies_fails() -> None:
    with (
        served_generator(lambda _: httpx2.Response(200, json=completion(None))) as (
            generator,
            requests,
        ),
        pytest.raises(ModelServiceError, match="returned no reply"),
    ):
        generator.generate(TEXT, SCHEMA, 16)
    assert len(requests) == 3


def test_no_contents_send_no_request() -> None:
    with served_generator(lambda _: httpx2.Response(500)) as (generator, requests):
        assert generator.generate_many([], SCHEMA, 16).replies == []
    assert requests == []


def test_the_client_needs_a_key() -> None:
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY must be set"):
        openrouter_client("")
