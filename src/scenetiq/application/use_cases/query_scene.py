from scenetiq.application.errors import InvalidRequestError
from scenetiq.application.grounding.query.query_answerer import QueryAnswerer, SearchableScene
from scenetiq.application.use_cases.ports import SceneReader, SceneStore
from scenetiq.application.use_cases.ready_scene import require_ready_scene
from scenetiq.domain.camera import Viewer
from scenetiq.domain.query import Answer


class QueryScene:
    def __init__(self, store: SceneStore, scenes: SceneReader, answerer: QueryAnswerer) -> None:
        self._store = store
        self._scenes = scenes
        self._answerer = answerer

    def run(self, scene_id: str, text: str, viewer: Viewer | None) -> Answer:
        require_ready_scene(self._store, scene_id)
        text = text.strip()
        if not text:
            raise InvalidRequestError("Query text is empty")
        scene = SearchableScene(
            self._scenes.load_instances(scene_id),
            self._scenes.load_viewers(scene_id),
            lambda instance_id: self._scenes.load_crop(scene_id, instance_id),
        )
        return self._answerer.answer(text, scene, viewer)
