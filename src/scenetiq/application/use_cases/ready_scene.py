from scenetiq.application.errors import ConflictError, UnknownSceneError
from scenetiq.application.use_cases.ports import SceneStore
from scenetiq.domain.job import JobStatus


def require_ready_scene(store: SceneStore, scene_id: str) -> None:
    record = store.get_scene(scene_id)
    if record is None:
        raise UnknownSceneError
    if record.status is not JobStatus.SUCCEEDED:
        raise ConflictError(f"Scene is not ready: its job is {record.status.value}")
