from fastapi import APIRouter, status

from scenetiq.application.errors import UnknownJobError
from scenetiq.domain.job import JobEvent, JobEventKind, Stage
from scenetiq.presentation.api.dependencies import BackendDep
from scenetiq.presentation.api.schemas import CancelOut, JobOut, NoteOut, StageOut

router = APIRouter()


@router.get("/jobs/{job_id}")
def get_job(backend: BackendDep, job_id: str) -> JobOut:
    record = backend.scenes.get_job(job_id)
    if record is None:
        raise UnknownJobError
    events = backend.scenes.job_events(job_id)
    return JobOut(
        job_id=record.job_id,
        scene_id=record.scene_id,
        status=record.status,
        stage=_stage(record.stage),
        error=record.error,
        started_at=record.started_at,
        finished_at=record.finished_at,
        cancel_requested=backend.runner.cancel_requested(job_id) and record.unfinished,
        stages=_stage_timings(events, record.finished_at),
        notes=[
            NoteOut(at=e.at, stage=_stage(e.stage), message=e.message)
            for e in events
            if e.kind is JobEventKind.NOTE
        ],
    )


@router.post("/jobs/{job_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
def cancel_job(backend: BackendDep, job_id: str) -> CancelOut:
    backend.cancel_job.run(job_id)
    return CancelOut(job_id=job_id, status="cancelling")


def _stage(stage: str | None) -> Stage | None:
    return None if stage is None else Stage(stage)


def _stage_timings(events: list[JobEvent], finished_at: str | None) -> list[StageOut]:
    starts = [e for e in events if e.kind is JobEventKind.STAGE and e.stage is not None]
    ends = [e.at for e in starts[1:]] + [finished_at][: len(starts)]
    return [
        StageOut(stage=Stage(e.stage), started_at=e.at, finished_at=end)
        for e, end in zip(starts, ends, strict=True)
    ]
