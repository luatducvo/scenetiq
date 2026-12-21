from fastapi import APIRouter, status
from fastapi.responses import FileResponse

from scenetiq.domain.scene_record import SceneRecord
from scenetiq.presentation.api.dependencies import BackendDep, ready_reconstructions
from scenetiq.presentation.api.schemas import (
    BINARY_RESPONSE,
    InstanceOut,
    SceneCreatedOut,
    SceneIn,
    SceneOut,
)

router = APIRouter()


@router.post("/scenes", status_code=status.HTTP_201_CREATED)
def create_scene(body: SceneIn, backend: BackendDep) -> SceneCreatedOut:
    record = backend.create_scene.run(body.name, body.capture_id)
    return SceneCreatedOut(scene_id=record.scene_id, job_id=record.job_id)


@router.get("/scenes")
def list_scenes(backend: BackendDep) -> list[SceneOut]:
    return [_scene_summary(r) for r in backend.scenes.list_scenes()]


@router.delete("/scenes/{scene_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_scene(backend: BackendDep, scene_id: str) -> None:
    backend.delete_scene.run(scene_id)


@router.get(
    "/scenes/{scene_id}/viewer-cloud", response_class=FileResponse, responses=BINARY_RESPONSE
)
def get_viewer_cloud(backend: BackendDep, scene_id: str) -> FileResponse:
    path = ready_reconstructions(backend, scene_id).ensure_viewer_cloud(scene_id)
    return FileResponse(
        path, media_type="application/octet-stream", headers={"Content-Encoding": "gzip"}
    )


@router.get("/scenes/{scene_id}/instances")
def get_instances(backend: BackendDep, scene_id: str) -> list[InstanceOut]:
    instances = ready_reconstructions(backend, scene_id).load_instances(scene_id)
    return [InstanceOut(instance_id=i.instance_id, name=i.caption.name) for i in instances]


def _scene_summary(record: SceneRecord) -> SceneOut:
    return SceneOut(
        scene_id=record.scene_id,
        job_id=record.job_id,
        name=record.name,
        created_at=record.created_at,
        status=record.status,
        started_at=record.started_at,
        finished_at=record.finished_at,
        instance_count=record.instance_count,
    )
