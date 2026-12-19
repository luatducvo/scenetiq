from scenetiq.application.errors import ConflictError, UnknownSceneError
from scenetiq.application.use_cases.ports import SceneFolders, SceneStore


class DeleteScene:
    def __init__(self, store: SceneStore, folders: SceneFolders) -> None:
        self._store = store
        self._folders = folders

    def run(self, scene_id: str) -> None:
        record = self._store.get_scene(scene_id)
        if record is None:
            raise UnknownSceneError
        if record.unfinished:
            raise ConflictError("Scene job still running")
        self._store.delete_scene(scene_id)
        self._folders.delete_scene(scene_id)
