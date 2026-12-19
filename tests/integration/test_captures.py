from tests.integration.conftest import Backend, photo


def test_a_request_without_the_token_is_refused(backend: Backend) -> None:
    reply = backend.client.get("/health", headers={"Authorization": "Bearer wrong"})
    assert reply.status_code == 401


def test_a_capture_outside_the_view_limits_is_refused(backend: Backend) -> None:
    reply = backend.client.post("/captures", json={"view_count": 0})
    assert reply.status_code == 422
    assert reply.json()["detail"] == "a Capture needs 1-2000 images, got 0"


def test_a_view_must_be_a_matching_jpg_or_png(backend: Backend) -> None:
    capture_id = backend.start_capture()
    assert backend.add_view(capture_id, 0, "a.txt") == 415
    assert backend.add_view(capture_id, 0, "a.jpg", b"not an image") == 415
    assert backend.add_view(capture_id, 0, "a.jpg", photo("PNG")) == 415
    assert backend.add_view(capture_id, 0, "a.PNG", photo("PNG")) == 204


def test_a_view_index_outside_the_capture_is_refused(backend: Backend) -> None:
    assert backend.add_view(backend.start_capture(2), 2) == 422


def test_an_unknown_capture_is_not_found(backend: Backend) -> None:
    assert backend.add_view("0" * 32, 0) == 404
    reply = backend.client.post("/scenes", json={"name": "Room", "capture_id": "0" * 32})
    assert reply.status_code == 404


def test_a_second_upload_of_a_view_replaces_the_first(backend: Backend) -> None:
    capture_id = backend.start_capture(1)
    assert backend.add_view(capture_id, 0) == 204
    assert backend.add_view(capture_id, 0, "b.png", photo("PNG")) == 204
    stored = [p.name for p in (backend.root / "captures" / capture_id / "views").iterdir()]
    assert stored == ["0000.png"]


def test_a_new_capture_drops_the_earlier_one(backend: Backend) -> None:
    first = backend.start_capture()
    backend.start_capture()
    assert backend.add_view(first, 0) == 404


def test_an_incomplete_capture_starts_no_scene(backend: Backend) -> None:
    capture_id = backend.start_capture(2)
    backend.add_view(capture_id, 0)
    reply = backend.client.post("/scenes", json={"name": "Room", "capture_id": capture_id})
    assert reply.status_code == 422
    assert reply.json()["detail"] == "received only 1 of this Capture's 2 Views"
    assert backend.client.get("/scenes").json() == []
    assert backend.client.get("/health").json()["job_running"] is False
