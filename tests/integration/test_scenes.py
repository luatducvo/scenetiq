import json

import numpy as np
import pytest

from scenetiq.domain.instance import Caption
from tests.integration.conftest import Backend
from tests.support.factories import make_instance
from tests.support.pipelines import small_reconstruction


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


def test_points_and_instance_ids_are_served_in_the_same_order(
    backend: Backend, scene_id: str
) -> None:
    points = backend.client.get(f"/scenes/{scene_id}/points")
    assert points.headers["content-type"] == "application/octet-stream"
    header, _, body = points.content.partition(b"end_header\n")
    assert b"element vertex 3" in header
    assert len(body) == 3 * 15
    ids = backend.client.get(f"/scenes/{scene_id}/instance-ids").content
    assert np.frombuffer(ids, dtype="<i4").tolist() == [0, 1, -1]


def test_instances_are_listed(backend: Backend, scene_id: str) -> None:
    rows = backend.client.get(f"/scenes/{scene_id}/instances").json()
    assert [(r["instance_id"], r["name"]) for r in rows] == [(0, "chair"), (1, "table")]
    assert rows[1]["bbox_min"] == [2.0, 0.0, 0.0]


def test_a_query_returns_the_matching_instance(backend: Backend, scene_id: str) -> None:
    viewer = {"position": [0, 0, 0], "forward": [0, 0, 1]}
    reply = backend.client.post(
        f"/scenes/{scene_id}/query", json={"text": "chair", "viewer": viewer}
    )
    assert reply.status_code == 200
    assert reply.json() == {
        "matches": [
            {
                "instance_id": 0,
                "score": 1.0,
                "image_score": 1.0,
                "caption_score": 1.0,
                "caption_aspect": "identity",
                "anchors": [],
            }
        ],
        "relations_applied": False,
        "relations_stated": False,
        "unsupported": [],
        "parse_failed": False,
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
    for path in ("points", "instance-ids", "instances"):
        assert backend.client.get(f"/scenes/unknown/{path}").status_code == 404
    assert backend.client.post("/scenes/unknown/query", json={"text": " "}).status_code == 404
    assert backend.client.delete("/scenes/unknown").status_code == 404


def test_a_deleted_scene_leaves_nothing(backend: Backend, scene_id: str) -> None:
    (scene,) = backend.client.get("/scenes").json()
    assert backend.client.delete(f"/scenes/{scene_id}").status_code == 204
    assert backend.client.get("/scenes").json() == []
    assert backend.client.get(f"/jobs/{scene['job_id']}").status_code == 404
    assert not (backend.root / "scenes" / scene_id).exists()
