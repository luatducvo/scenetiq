from __future__ import annotations

from dataclasses import dataclass

from scenetiq.domain.job import JobStatus


@dataclass(frozen=True)
class SceneRecord:
    scene_id: str
    job_id: str
    name: str
    created_at: str
    status: JobStatus
    stage: str | None
    error: str | None
    started_at: str | None = None
    finished_at: str | None = None
    instance_count: int | None = None

    @property
    def unfinished(self) -> bool:
        return self.status in (JobStatus.QUEUED, JobStatus.RUNNING)
