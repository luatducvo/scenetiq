import sqlite3
from contextlib import closing
from pathlib import Path

from tests.integration.conftest import Backend, open_backend, photo


def test_a_job_succeeds_and_records_its_stages_and_notes(backend: Backend) -> None:
    created = backend.create_scene()
    job = backend.finished_job(created["job_id"])
    assert (job["status"], job["error"], job["scene_id"]) == (
        "succeeded",
        None,
        created["scene_id"],
    )
    assert [s["stage"] for s in job["stages"]] == ["reconstructing", "masking"]
    assert job["stages"][0]["finished_at"] == job["stages"][1]["started_at"]
    assert job["stages"][1]["finished_at"] == job["finished_at"]
    assert [(n["stage"], n["message"]) for n in job["notes"]] == [
        ("reconstructing", "Reconstructed.")
    ]
    (scene,) = backend.client.get("/scenes").json()
    assert (scene["name"], scene["status"], scene["instance_count"]) == ("Room", "succeeded", 2)


def test_the_pipeline_gets_the_views_in_order(backend: Backend) -> None:
    created = backend.create_scene(3)
    backend.finished_job(created["job_id"])
    views = backend.root / "scenes" / created["scene_id"] / "views"
    (capture,) = backend.pipeline.captures
    assert [v.path for v in capture.views] == [views / f"{i:04d}.jpg" for i in range(3)]
    assert not any((backend.root / "captures").iterdir())


def test_the_view_stride_skips_views(tmp_path: Path) -> None:
    client, pipeline, reranker = open_backend(tmp_path, view_stride=2)
    with client:
        backend = Backend(client, tmp_path, pipeline, reranker)
        backend.finished_job(backend.create_scene(3)["job_id"])
    assert [v.path.stem for v in pipeline.captures[0].views] == ["0000", "0002"]


def test_a_failed_job_keeps_its_error_and_frees_the_runner(backend: Backend) -> None:
    backend.pipeline.error = RuntimeError("out of memory")
    created = backend.create_scene()
    job = backend.finished_job(created["job_id"])
    assert (job["status"], job["error"], job["stage"]) == ("failed", "out of memory", "masking")
    assert backend.client.get(f"/scenes/{created['scene_id']}/points").status_code == 409
    assert backend.client.post(f"/jobs/{created['job_id']}/cancel").status_code == 409
    backend.pipeline.error = None
    assert backend.finished_job(backend.create_scene()["job_id"])["status"] == "succeeded"


def test_a_running_job_blocks_another_and_can_be_cancelled(backend: Backend) -> None:
    capture_id = backend.start_capture(1)
    backend.add_view(capture_id, 0)
    backend.pipeline.blocking = True
    reply = backend.client.post("/scenes", json={"name": "Room", "capture_id": capture_id})
    created = reply.json()
    assert backend.pipeline.started.wait(10)
    assert backend.client.get("/health").json()["job_running"] is True
    assert backend.client.post("/captures", json={"view_count": 1}).status_code == 409
    assert backend.client.delete(f"/scenes/{created['scene_id']}").status_code == 409

    cancelled = backend.client.post(f"/jobs/{created['job_id']}/cancel")
    assert cancelled.status_code == 202
    assert cancelled.json() == {"job_id": created["job_id"], "status": "cancelling"}
    assert backend.client.get(f"/jobs/{created['job_id']}").json()["cancel_requested"] is True
    backend.pipeline.resume.set()
    job = backend.finished_job(created["job_id"])
    assert (job["status"], job["error"], job["cancel_requested"]) == ("cancelled", None, False)
    assert not (backend.root / "scenes" / created["scene_id"]).exists()
    assert len(job["notes"]) == 1


def test_an_unknown_job_is_not_found(backend: Backend) -> None:
    assert backend.client.get("/jobs/unknown").status_code == 404
    assert backend.client.post("/jobs/unknown/cancel").status_code == 404


def test_a_restart_fails_unfinished_jobs(tmp_path: Path) -> None:
    client, pipeline, reranker = open_backend(tmp_path)
    with client:
        backend = Backend(client, tmp_path, pipeline, reranker)
        created = backend.create_scene()
        backend.finished_job(created["job_id"])
    with closing(sqlite3.connect(tmp_path / "scenetiq.db")) as db, db:
        db.execute("UPDATE scenes SET status = 'running'")
    client, _, _ = open_backend(tmp_path)
    with client:
        job = client.get(f"/jobs/{created['job_id']}").json()
    assert (job["status"], job["error"]) == ("failed", "interrupted by restart")


def test_a_database_without_the_added_columns_is_upgraded(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "scenetiq.db")) as db, db:
        db.execute(
            "CREATE TABLE scenes (scene_id TEXT PRIMARY KEY, job_id TEXT UNIQUE NOT NULL,"
            " name TEXT NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL,"
            " stage TEXT, error TEXT)"
        )
        db.execute("INSERT INTO scenes VALUES ('s', 'j', 'Old', '2026', 'succeeded', NULL, NULL)")
    client, _, _ = open_backend(tmp_path)
    with client:
        (scene,) = client.get("/scenes").json()
    assert (scene["name"], scene["started_at"], scene["instance_count"]) == ("Old", None, None)


def test_a_photo_is_stored_as_uploaded(backend: Backend) -> None:
    capture_id = backend.start_capture(1)
    data = photo()
    backend.add_view(capture_id, 0, "a.jpeg", data)
    stored = backend.root / "captures" / capture_id / "views" / "0000.jpeg"
    assert stored.read_bytes() == data
