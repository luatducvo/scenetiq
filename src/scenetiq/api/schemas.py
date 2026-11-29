from typing import Any, Literal

from pydantic import BaseModel, Field

from scenetiq.domain.jobs import JobStatus
from scenetiq.domain.scene import Aspect

ID_PATTERN = "^[0-9a-f]{32}$"  # capture ids become directory names, so never accept a path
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
    query_top_k: int
    query_max_top_k: int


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
    stage: str
    started_at: str
    finished_at: str | None


class NoteOut(BaseModel):
    at: str
    stage: str | None
    message: str


class JobOut(BaseModel):
    job_id: str
    scene_id: str
    status: JobStatus
    stage: str | None
    error: str | None
    started_at: str | None
    finished_at: str | None
    cancel_requested: bool
    stages: list[StageOut]
    notes: list[NoteOut]


class InstanceOut(BaseModel):
    instance_id: int
    centroid: tuple[float, float, float]
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    name: str | None


class QueryIn(BaseModel):
    text: str = Field(max_length=500)
    top_k: int | None = None


class AnchorOut(BaseModel):
    instance_id: int
    phrase: str


class MatchOut(BaseModel):
    instance_id: int
    score: float
    image_score: float
    caption_score: float | None
    caption_aspect: Aspect | None
    anchors: list[AnchorOut]


class CancelOut(BaseModel):
    job_id: str
    status: Literal["cancelling"]


class QueryOut(BaseModel):
    matches: list[MatchOut]
    relations_applied: bool
    relations_stated: bool
    unsupported: list[str]
    parse_failed: bool
