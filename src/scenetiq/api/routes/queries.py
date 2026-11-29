from fastapi import APIRouter, HTTPException, status

from scenetiq.api.dependencies import ModelsDep, StoreDep, ready_reconstruction_dir
from scenetiq.api.schemas import AnchorOut, MatchOut, QueryIn, QueryOut
from scenetiq.query.answer import QUERY_MAX_TOP_K, QUERY_TOP_K, answer_query
from scenetiq.query.ranking import MissingEmbeddingsError
from scenetiq.storage.artifacts import load_instances

router = APIRouter()


@router.post("/scenes/{scene_id}/query")
def query_scene(store: StoreDep, models: ModelsDep, scene_id: str, body: QueryIn) -> QueryOut:
    directory = ready_reconstruction_dir(store, scene_id)
    text = body.text.strip()
    if not text:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Query text is empty")
    top_k = QUERY_TOP_K if body.top_k is None else body.top_k
    if not 1 <= top_k <= QUERY_MAX_TOP_K:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"top_k must be 1-{QUERY_MAX_TOP_K}, got {top_k}",
        )
    try:
        answer = answer_query(
            text,
            top_k,
            load_instances(directory),
            models.text_encoder,
            models.caption_encoder,
            models.query_parser,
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
