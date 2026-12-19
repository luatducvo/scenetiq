import io
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scenetiq.api.dependencies import Models
from scenetiq.application.grounding.query.query_answerer import QueryModels
from scenetiq.config import Settings
from scenetiq.domain.query import ParsedQuery, QueryObject
from scenetiq.main import create_app
from tests.support.factories import vector
from tests.support.fakes import (
    FakeLabelMatcher,
    FakeQueryEncoder,
    FakeQueryParser,
    FakeReranker,
    FakeTextEncoder,
)
from tests.support.pipelines import FakePipeline

TOKEN = "test-token"


def photo(image_format: str = "JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), (120, 30, 30)).save(buffer, format=image_format)
    return buffer.getvalue()


@dataclass
class Backend:
    client: TestClient
    root: Path
    pipeline: FakePipeline
    reranker: FakeReranker

    def start_capture(self, view_count: int = 2) -> str:
        reply = self.client.post("/captures", json={"view_count": view_count})
        assert reply.status_code == 201
        return reply.json()["capture_id"]

    def add_view(self, capture_id: str, index: int, name: str = "a.jpg", data: bytes = b"") -> int:
        return self.client.post(
            f"/captures/{capture_id}/views",
            data={"index": str(index)},
            files={"image": (name, data or photo())},
        ).status_code

    def create_scene(self, view_count: int = 2) -> dict[str, str]:
        capture_id = self.start_capture(view_count)
        for index in range(view_count):
            assert self.add_view(capture_id, index) == 204
        reply = self.client.post("/scenes", json={"name": "Room", "capture_id": capture_id})
        assert reply.status_code == 201
        return reply.json()

    def finished_job(self, job_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = self.client.get(f"/jobs/{job_id}").json()
            idle = not self.client.get("/health").json()["job_running"]
            if idle and job["status"] in ("succeeded", "failed", "cancelled"):
                return job
            time.sleep(0.01)
        raise AssertionError("the job did not finish")


def open_backend(root: Path, **overrides: Any) -> tuple[TestClient, FakePipeline, FakeReranker]:
    pipeline, reranker = FakePipeline(), FakeReranker(None)
    vectors = {"chair": vector(1.0, 0.0)}
    models = Models(
        pipeline,
        QueryModels(
            FakeTextEncoder(vectors),
            FakeQueryEncoder(vectors),
            FakeQueryParser(ParsedQuery((QueryObject("a", "chair", categories=("chair",)),), "a")),
            FakeLabelMatcher({}),
            reranker,
        ),
    )
    settings = Settings.from_overrides(TOKEN, {"storage_root": str(root), **overrides})
    client = TestClient(create_app(settings, models), headers={"Authorization": f"Bearer {TOKEN}"})
    return client, pipeline, reranker


@pytest.fixture
def backend(tmp_path: Path) -> Generator[Backend]:
    client, pipeline, reranker = open_backend(tmp_path)
    with client:
        yield Backend(client, tmp_path, pipeline, reranker)
        pipeline.resume.set()
