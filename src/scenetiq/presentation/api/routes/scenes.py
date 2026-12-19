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


@router.get("/scenes/{scene_id}/points", response_class=FileResponse, responses=BINARY_RESPONSE)
def get_points(backend: BackendDep, scene_id: str) -> FileResponse:
    path = ready_reconstructions(backend, scene_id).points_path(scene_id)
    return FileResponse(path, media_type="application/octet-stream")


@router.get(
    "/scenes/{scene_id}/instance-ids", response_class=FileResponse, responses=BINARY_RESPONSE
)
def get_instance_ids(backend: BackendDep, scene_id: str) -> FileResponse:
    path = ready_reconstructions(backend, scene_id).instance_ids_path(scene_id)
    return FileResponse(path, media_type="application/octet-stream")


@router.get("/scenes/{scene_id}/instances")
def get_instances(backend: BackendDep, scene_id: str) -> list[InstanceOut]:
    instances = ready_reconstructions(backend, scene_id).load_instances(scene_id)
    return [
        InstanceOut(
            instance_id=inst.instance_id,
            centroid=inst.centroid.tolist(),
            bbox_min=inst.bbox_min.tolist(),
            bbox_max=inst.bbox_max.tolist(),
            name=inst.caption.name,
        )
        for inst in instances
    ]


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
