from fastapi import APIRouter, HTTPException, status

from scenetiq.api.dependencies import ModelsDep, StoreDep, ready_reconstruction_dir
from scenetiq.api.schemas import AnchorOut, MatchOut, QueryIn, QueryOut
from scenetiq.domain.query import Viewer
from scenetiq.storage.artifacts import load_instances
from scenetiq.understanding.query.answer import answer_query
from scenetiq.understanding.query.ranking import MissingEmbeddingsError

router = APIRouter()


@router.post("/scenes/{scene_id}/query")
def query_scene(store: StoreDep, models: ModelsDep, scene_id: str, body: QueryIn) -> QueryOut:
    directory = ready_reconstruction_dir(store, scene_id)
    text = body.text.strip()
    if not text:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Query text is empty")
    try:
        answer = answer_query(
            text,
            load_instances(directory),
            models.text_encoder,
            models.caption_encoder,
            models.query_parser,
            models.label_matcher,
            None if body.viewer is None else Viewer(body.viewer.position, body.viewer.forward),
        )
    except MissingEmbeddingsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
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
