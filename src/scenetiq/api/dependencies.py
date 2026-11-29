import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NamedTuple

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from scenetiq.config import Settings
from scenetiq.domain.jobs import JobStatus
from scenetiq.jobs import JobRunner
from scenetiq.storage.scene_store import SceneStore

if TYPE_CHECKING:
    from scenetiq.pipeline.model_pipeline import ModelPipeline
    from scenetiq.pipeline.models.qwen3_embedding import Qwen3Embedder
    from scenetiq.pipeline.models.siglip2 import SigLIP2
    from scenetiq.query.parser import VLMQueryParser


class Models(NamedTuple):
    pipeline: "ModelPipeline"
    text_encoder: "SigLIP2"
    caption_encoder: "Qwen3Embedder"
    query_parser: "VLMQueryParser"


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
