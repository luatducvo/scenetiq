from scenetiq.application.errors import ConflictError, UnknownSceneError
from scenetiq.application.repositories import ReconstructionRepository, SceneRepository


class DeleteScene:
    def __init__(self, scenes: SceneRepository, reconstructions: ReconstructionRepository) -> None:
        self._scenes = scenes
        self._reconstructions = reconstructions

    def run(self, scene_id: str) -> None:
        record = self._scenes.get_scene(scene_id)
        if record is None:
            raise UnknownSceneError
        if record.unfinished:
            raise ConflictError("Scene job still running")
        self._scenes.delete_scene(scene_id)
        self._reconstructions.delete_scene(scene_id)
