import secrets
from pathlib import Path
from typing import Annotated, NamedTuple

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from scenetiq.config import Settings
from scenetiq.domain.jobs import JobStatus
from scenetiq.grounding.query.answer import QueryEncoder, QueryParser, TextEncoder
from scenetiq.grounding.query.labels import LabelMatcher
from scenetiq.grounding.query.rerank import Reranker
from scenetiq.jobs import JobRunner, Pipeline
from scenetiq.storage.scene_store import SceneStore


class Models(NamedTuple):
    pipeline: Pipeline
    text_encoder: TextEncoder
    caption_encoder: QueryEncoder
    query_parser: QueryParser
    label_matcher: LabelMatcher
    reranker: Reranker | None = None


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_models(request: Request) -> Models:
    return request.app.state.models


def get_store(request: Request) -> SceneStore:
    return request.app.state.store


def get_runner(request: Request) -> JobRunner:
    return request.app.state.runner


SettingsDep = Annotated[Settings, Depends(get_settings)]
ModelsDep = Annotated[Models, Depends(get_models)]
StoreDep = Annotated[SceneStore, Depends(get_store)]
RunnerDep = Annotated[JobRunner, Depends(get_runner)]

_bearer = HTTPBearer(auto_error=False)


def require_token(
    settings: SettingsDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    if creds is None or not secrets.compare_digest(creds.credentials, settings.token):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid token")


def ready_reconstruction_dir(store: SceneStore, scene_id: str) -> Path:
    record = store.get_scene(scene_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Scene")
    if record.status is not JobStatus.SUCCEEDED:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Scene is not ready: its job is {record.status.value}",
        )
    return store.reconstruction_dir(scene_id)
