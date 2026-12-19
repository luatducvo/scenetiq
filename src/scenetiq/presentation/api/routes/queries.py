from fastapi import APIRouter

from scenetiq.domain.camera import Viewer
from scenetiq.presentation.api.dependencies import BackendDep
from scenetiq.presentation.api.schemas import AnchorOut, MatchOut, QueryIn, QueryOut

router = APIRouter()


@router.post("/scenes/{scene_id}/query")
def query_scene(backend: BackendDep, scene_id: str, body: QueryIn) -> QueryOut:
    viewer = None if body.viewer is None else Viewer(body.viewer.position, body.viewer.forward)
    answer = backend.query_scene.run(scene_id, body.text, viewer)
    return QueryOut(
        matches=[
            MatchOut(
                instance_id=m.instance_id,
                score=m.score,
                image_score=m.image_score,
                caption_score=m.caption_score,
                caption_aspect=m.caption_aspect,
                anchors=[AnchorOut(instance_id=a.instance_id, phrase=a.phrase) for a in m.anchors],
            )
            for m in answer.matches
        ],
        relations_applied=answer.relations_applied,
        relations_stated=answer.relations_stated,
        unsupported=list(answer.unsupported),
        parse_failed=answer.parse_failed,
    )
