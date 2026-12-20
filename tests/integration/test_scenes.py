import json

import numpy as np
import pytest

from scenetiq.domain.instance import Caption
from tests.integration.conftest import Backend
from tests.support.factories import make_instance
from tests.support.pipelines import small_reconstruction
from tests.support.viewer_cloud import decode_viewer_cloud


@pytest.fixture
def scene_id(backend: Backend) -> str:
    created = backend.create_scene()
    assert backend.finished_job(created["job_id"])["status"] == "succeeded"
    return created["scene_id"]


def test_the_scene_directory_keeps_its_format(backend: Backend, scene_id: str) -> None:
    directory = backend.root / "scenes" / scene_id / "reconstruction"
    names = sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*"))
    assert names == [
        "cameras.npz",
        "caption_embeddings.npy",
        "crops",
        "crops/0.jpg",
        "crops/1.jpg",
        "embeddings.npy",
        "instance_ids.bin",
        "instances.json",
        "points.ply",
        "viewer_cloud.bin.gz",
    ]
    rows = json.loads((directory / "instances.json").read_text())
    assert rows[0] == {
        "instance_id": 0,
        "centroid": [0.5, 0.5, 0.5],
        "bbox_min": [0.0, 0.0, 0.0],
        "bbox_max": [1.0, 1.0, 1.0],
        "caption": {
            "name": "chair",
            "synonyms": ["seat"],
            "identity": "A chair.",
            "appearance": "",
            "material": "",
            "use": "",
        },
        "point_count": 0,
        "confidence": 1.0,
        "color": None,
    }
    assert np.load(directory / "embeddings.npy").tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert np.load(directory / "caption_embeddings.npy").shape == (2, 4, 2)
    with np.load(directory / "cameras.npz") as cameras:
        assert cameras.files == ["cam_to_world"]


def test_the_viewer_cloud_holds_points_colors_and_instance_ids(
    backend: Backend, scene_id: str
) -> None:
    reply = backend.client.get(f"/scenes/{scene_id}/viewer-cloud")
    assert reply.headers["content-type"] == "application/octet-stream"
    assert reply.headers["content-encoding"] == "gzip"
    expected = small_reconstruction()
    points, colors, ids = decode_viewer_cloud(reply.content)
    assert np.allclose(points, expected.points, atol=1e-4)
    assert np.array_equal(colors, expected.colors)
    assert ids.tolist() == [0, 1, -1]


def test_a_scene_stored_without_a_viewer_cloud_gets_one(backend: Backend, scene_id: str) -> None:
    path = backend.root / "scenes" / scene_id / "reconstruction" / "viewer_cloud.bin.gz"
    stored = path.read_bytes()
    path.unlink()
    assert backend.client.get(f"/scenes/{scene_id}/viewer-cloud").status_code == 200
    assert path.read_bytes() == stored


def test_a_large_json_reply_is_compressed(backend: Backend) -> None:
    reply = backend.client.get("/openapi.json")
    assert reply.headers["content-encoding"] == "gzip"


def test_instances_are_listed(backend: Backend, scene_id: str) -> None:
    rows = backend.client.get(f"/scenes/{scene_id}/instances").json()
    assert rows == [{"instance_id": 0, "name": "chair"}, {"instance_id": 1, "name": "table"}]


def test_a_query_returns_the_matching_instance(backend: Backend, scene_id: str) -> None:
    viewer = {"position": [0, 0, 0], "forward": [0, 0, 1]}
    reply = backend.client.post(
        f"/scenes/{scene_id}/query", json={"text": "chair", "viewer": viewer}
    )
    assert reply.status_code == 200
    assert reply.json() == {
        "matches": [{"instance_id": 0, "score": 1.0}],
        "relations_applied": False,
    }


def test_an_empty_query_is_refused(backend: Backend, scene_id: str) -> None:
    reply = backend.client.post(f"/scenes/{scene_id}/query", json={"text": "  "})
    assert (reply.status_code, reply.json()["detail"]) == (422, "Query text is empty")


def test_a_query_without_stored_embeddings_conflicts(backend: Backend) -> None:
    def without_embeddings():
        reconstruction = small_reconstruction()
        reconstruction.instances = [make_instance(0, caption=Caption("chair"))]
        return reconstruction

    backend.pipeline.result = without_embeddings
    created = backend.create_scene()
    backend.finished_job(created["job_id"])
    reply = backend.client.post(f"/scenes/{created['scene_id']}/query", json={"text": "chair"})
    assert reply.status_code == 409


def test_an_unknown_scene_is_not_found(backend: Backend) -> None:
    for path in ("viewer-cloud", "instances"):
        assert backend.client.get(f"/scenes/unknown/{path}").status_code == 404
    assert backend.client.post("/scenes/unknown/query", json={"text": " "}).status_code == 404
    assert backend.client.delete("/scenes/unknown").status_code == 404


def test_a_deleted_scene_leaves_nothing(backend: Backend, scene_id: str) -> None:
    (scene,) = backend.client.get("/scenes").json()
    assert backend.client.delete(f"/scenes/{scene_id}").status_code == 204
    assert backend.client.get("/scenes").json() == []
    assert backend.client.get(f"/jobs/{scene['job_id']}").status_code == 404
    assert not (backend.root / "scenes" / scene_id).exists()
