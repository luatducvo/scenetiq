import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from scenetiq.application.jobs.job_runner import JobRunner
from scenetiq.application.repositories import ReconstructionRepository, SceneRepository
from scenetiq.application.use_cases.cancel_job import CancelJob
from scenetiq.application.use_cases.create_scene import CreateScene
from scenetiq.application.use_cases.delete_scene import DeleteScene
from scenetiq.application.use_cases.query_scene import QueryScene
from scenetiq.application.use_cases.ready_scene import require_ready_scene
from scenetiq.application.use_cases.upload_capture import AddView, StartCapture
from scenetiq.config import Settings


@dataclass(frozen=True)
class Backend:
    scenes: SceneRepository
    reconstructions: ReconstructionRepository
    runner: JobRunner
    start_capture: StartCapture
    add_view: AddView
    create_scene: CreateScene
    delete_scene: DeleteScene
    cancel_job: CancelJob
    query_scene: QueryScene


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_backend(request: Request) -> Backend:
    return request.app.state.backend


SettingsDep = Annotated[Settings, Depends(get_settings)]
BackendDep = Annotated[Backend, Depends(get_backend)]

_bearer = HTTPBearer(auto_error=False)


def require_token(
    settings: SettingsDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    if creds is None or not secrets.compare_digest(creds.credentials, settings.token):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid token")


def ready_reconstructions(backend: Backend, scene_id: str) -> ReconstructionRepository:
    require_ready_scene(backend.scenes, scene_id)
    return backend.reconstructions
