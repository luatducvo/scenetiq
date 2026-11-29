from fastapi import APIRouter, HTTPException, status

from scenetiq.api.dependencies import RunnerDep, StoreDep
from scenetiq.api.schemas import CancelOut, JobOut, NoteOut, StageOut
from scenetiq.domain.jobs import JobEvent, JobEventKind, JobStatus

router = APIRouter()


@router.get("/jobs/{job_id}")
def get_job(store: StoreDep, runner: RunnerDep, job_id: str) -> JobOut:
    record = store.get_job(job_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown job")
    events = store.job_events(job_id)
    return JobOut(
        job_id=record.job_id,
        scene_id=record.scene_id,
        status=record.status,
        stage=record.stage,
        error=record.error,
        started_at=record.started_at,
        finished_at=record.finished_at,
        cancel_requested=runner.cancel_requested(job_id)
        and record.status in (JobStatus.QUEUED, JobStatus.RUNNING),
        stages=_stage_timings(events, record.finished_at),
        notes=[
            NoteOut(at=e.at, stage=e.stage, message=e.message)
            for e in events
            if e.kind is JobEventKind.NOTE
        ],
    )


@router.post("/jobs/{job_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
def cancel_job(store: StoreDep, runner: RunnerDep, job_id: str) -> CancelOut:
    record = store.get_job(job_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown job")
    if record.status not in (JobStatus.QUEUED, JobStatus.RUNNING):
        raise HTTPException(status.HTTP_409_CONFLICT, f"job is {record.status.value}")
    if not runner.cancel(job_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "job is already finishing")
    return CancelOut(job_id=job_id, status="cancelling")


def _stage_timings(events: list[JobEvent], finished_at: str | None) -> list[StageOut]:
    starts = [e for e in events if e.kind is JobEventKind.STAGE and e.stage is not None]
    # A Stage ends when the next one starts; the last one when the job ends.
    ends = [e.at for e in starts[1:]] + [finished_at][: len(starts)]
    return [
        StageOut(stage=e.stage or "", started_at=e.at, finished_at=end)
        for e, end in zip(starts, ends, strict=True)
    ]
