from typing import Any, Literal

from pydantic import BaseModel, Field

from scenetiq.domain.job import JobStatus, Stage

ID_PATTERN = "^[0-9a-f]{32}$"
BINARY_RESPONSE: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}
    }
}


class HealthOut(BaseModel):
    status: Literal["ok"]
    job_running: bool


class OptionsOut(BaseModel):
    min_views: int
    max_views: int
    upload_max_side: int
    upload_jpeg_quality: float


class CaptureIn(BaseModel):
    view_count: int


class CaptureOut(BaseModel):
    capture_id: str


class SceneIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    capture_id: str = Field(pattern=ID_PATTERN)


class SceneCreatedOut(BaseModel):
    scene_id: str
    job_id: str


class SceneOut(BaseModel):
    scene_id: str
    job_id: str
    name: str
    created_at: str
    status: JobStatus
    started_at: str | None
    finished_at: str | None
    instance_count: int | None


class StageOut(BaseModel):
    stage: Stage
    started_at: str
    finished_at: str | None


class NoteOut(BaseModel):
    at: str
    stage: Stage | None
    message: str


class JobOut(BaseModel):
    job_id: str
    scene_id: str
    status: JobStatus
    stage: Stage | None
    error: str | None
    started_at: str | None
    finished_at: str | None
    cancel_requested: bool
    stages: list[StageOut]
    notes: list[NoteOut]


class InstanceOut(BaseModel):
    instance_id: int
    name: str


class ViewerIn(BaseModel):
    position: tuple[float, float, float]
    forward: tuple[float, float, float]


class QueryIn(BaseModel):
    text: str = Field(max_length=500)
    viewer: ViewerIn | None = None


class MatchOut(BaseModel):
    instance_id: int
    score: float


class CancelOut(BaseModel):
    job_id: str
    status: Literal["cancelling"]


class QueryOut(BaseModel):
    matches: list[MatchOut]
    relations_applied: bool
