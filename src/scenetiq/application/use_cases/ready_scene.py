from scenetiq.application.errors import ConflictError, UnknownSceneError
from scenetiq.application.repositories import SceneRepository
from scenetiq.domain.job import JobStatus


def require_ready_scene(scenes: SceneRepository, scene_id: str) -> None:
    record = scenes.get_scene(scene_id)
    if record is None:
        raise UnknownSceneError
    if record.status is not JobStatus.SUCCEEDED:
        raise ConflictError(f"Scene is not ready: its job is {record.status.value}")
