import pytest

from scenetiq.application.errors import ModelServiceError
from scenetiq.application.use_cases.query_scene import QueryScene
from tests.integration.conftest import Backend


def test_a_failed_model_service_is_reported_as_unavailable(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise ModelServiceError("the model service refused the request (HTTP 402)")

    monkeypatch.setattr(QueryScene, "run", fail)
    reply = backend.client.post("/scenes/any/query", json={"text": "chair"})
    assert reply.status_code == 503
    assert reply.json() == {"detail": "the model service refused the request (HTTP 402)"}
