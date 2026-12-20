from fastapi import APIRouter

from scenetiq.domain.camera import Viewer
from scenetiq.presentation.api.dependencies import BackendDep
from scenetiq.presentation.api.schemas import MatchOut, QueryIn, QueryOut

router = APIRouter()


@router.post("/scenes/{scene_id}/query")
def query_scene(backend: BackendDep, scene_id: str, body: QueryIn) -> QueryOut:
    viewer = None if body.viewer is None else Viewer(body.viewer.position, body.viewer.forward)
    answer = backend.query_scene.run(scene_id, body.text, viewer)
    return QueryOut(
        matches=[MatchOut(instance_id=m.instance_id, score=m.score) for m in answer.matches],
        relations_applied=answer.relations_applied,
    )
