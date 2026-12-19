from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from scenetiq.api.dependencies import RunnerDep, SettingsDep, StoreDep, ready_reconstruction_dir
from scenetiq.api.schemas import BINARY_RESPONSE, InstanceOut, SceneCreatedOut, SceneIn, SceneOut
from scenetiq.application.jobs.job_runner import JobBusyError
from scenetiq.domain.capture import Capture, View
from scenetiq.domain.job import JobStatus
from scenetiq.domain.scene_record import SceneRecord
from scenetiq.storage.artifacts import INSTANCE_IDS_FILE, POINTS_FILE, load_instances
from scenetiq.storage.scene_store import UnknownCaptureError

router = APIRouter()


@router.post("/scenes", status_code=status.HTTP_201_CREATED)
def create_scene(
    body: SceneIn, settings: SettingsDep, store: StoreDep, runner: RunnerDep
) -> SceneCreatedOut:
    try:
        view_count = store.capture_view_count(body.capture_id)
        received = store.received_view_count(body.capture_id)
        if received != view_count:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"received only {received} of this Capture's {view_count} Views",
            )
        runner.reserve()
    except JobBusyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except UnknownCaptureError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Capture") from exc
    try:
        record, paths = store.create_scene_from_capture(body.name, body.capture_id)
    except UnknownCaptureError as exc:
        runner.release()
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Capture") from exc
    except BaseException:
        runner.release()
        raise
    selected = paths[:: settings.view_stride]
    runner.start(record, Capture(views=[View(path=p) for p in selected]))
    return SceneCreatedOut(scene_id=record.scene_id, job_id=record.job_id)


@router.get("/scenes")
def list_scenes(store: StoreDep) -> list[SceneOut]:
    return [_scene_summary(r) for r in store.list_scenes()]


@router.delete("/scenes/{scene_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_scene(store: StoreDep, scene_id: str) -> None:
    record = store.get_scene(scene_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Scene")
    if record.status in (JobStatus.QUEUED, JobStatus.RUNNING):
        raise HTTPException(status.HTTP_409_CONFLICT, "Scene job still running")
    store.delete_scene(scene_id)


@router.get("/scenes/{scene_id}/points", response_class=FileResponse, responses=BINARY_RESPONSE)
def get_points(store: StoreDep, scene_id: str) -> FileResponse:
    directory = ready_reconstruction_dir(store, scene_id)
    return FileResponse(directory / POINTS_FILE, media_type="application/octet-stream")


@router.get(
    "/scenes/{scene_id}/instance-ids", response_class=FileResponse, responses=BINARY_RESPONSE
)
def get_instance_ids(store: StoreDep, scene_id: str) -> FileResponse:
    directory = ready_reconstruction_dir(store, scene_id)
    return FileResponse(directory / INSTANCE_IDS_FILE, media_type="application/octet-stream")


@router.get("/scenes/{scene_id}/instances")
def get_instances(store: StoreDep, scene_id: str) -> list[InstanceOut]:
    directory = ready_reconstruction_dir(store, scene_id)
    return [
        InstanceOut(
            instance_id=inst.instance_id,
            centroid=inst.centroid.tolist(),
            bbox_min=inst.bbox_min.tolist(),
            bbox_max=inst.bbox_max.tolist(),
            name=inst.caption.name,
        )
        for inst in load_instances(directory)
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
