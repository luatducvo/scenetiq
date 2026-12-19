from scenetiq.application.errors import InvalidRequestError
from scenetiq.application.grounding.query.query_answerer import QueryAnswerer, SearchableScene
from scenetiq.application.repositories import ReconstructionRepository, SceneRepository
from scenetiq.application.use_cases.ready_scene import require_ready_scene
from scenetiq.domain.camera import Viewer
from scenetiq.domain.query import Answer


class QueryScene:
    def __init__(
        self,
        scenes: SceneRepository,
        reconstructions: ReconstructionRepository,
        answerer: QueryAnswerer,
    ) -> None:
        self._scenes = scenes
        self._reconstructions = reconstructions
        self._answerer = answerer

    def run(self, scene_id: str, text: str, viewer: Viewer | None) -> Answer:
        require_ready_scene(self._scenes, scene_id)
        text = text.strip()
        if not text:
            raise InvalidRequestError("Query text is empty")
        scene = SearchableScene(
            self._reconstructions.load_instances(scene_id),
            self._reconstructions.load_viewers(scene_id),
            lambda instance_id: self._reconstructions.load_crop(scene_id, instance_id),
        )
        return self._answerer.answer(text, scene, viewer)
