import io
import logging
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi import Path as FastApiPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from scenetiq.api.jobs import JobBusyError, JobRunner
from scenetiq.api.progress import UploadProgress, report_progress
from scenetiq.config import Settings
from scenetiq.domain.query import ParsedQuery, QueryObject, QueryParseError
from scenetiq.domain.scene import Aspect, Capture, View
from scenetiq.query.ranking import QUERY_LOGGER, Match, MissingEmbeddingsError, run_query
from scenetiq.query.spatial import run_spatial_query
from scenetiq.storage.artifacts import INSTANCE_IDS_FILE, POINTS_FILE, load_instances
from scenetiq.storage.scene_store import (
    JobEvent,
    JobEventKind,
    JobStatus,
    SceneRecord,
    SceneStore,
    UnknownCaptureError,
)

if TYPE_CHECKING:
    from scenetiq.pipeline.model_pipeline import ModelPipeline
    from scenetiq.pipeline.models.qwen3_embedding import Qwen3TextEmbedder
    from scenetiq.pipeline.models.siglip2 import SigLIP2Encoder
    from scenetiq.query.parser import VLMQueryParser

logger = logging.getLogger(__name__)
_query_logger = logging.getLogger(QUERY_LOGGER)

_ALLOWED_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
_ID_PATTERN = "^[0-9a-f]{32}$"  # capture ids become directory names, so never accept a path
_QUERY_TOP_K = 5
_QUERY_MAX_TOP_K = 20
_QUERY_SCORE_RATIO = 0.5
_UPLOAD_MAX_SIDE = 2048
_UPLOAD_JPEG_QUALITY = 0.9
_BINARY: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}
    }
}


def create_app(
    settings: Settings,
    pipeline: "ModelPipeline",
    text_encoder: "SigLIP2Encoder",
    caption_encoder: "Qwen3TextEmbedder",
    query_parser: "VLMQueryParser",
) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        store = SceneStore(settings.storage_root)
        interrupted = store.fail_unfinished_jobs()
        if interrupted:
            logger.warning("marked %d unfinished job(s) failed after restart", interrupted)
        app.state.store = store
        app.state.runner = JobRunner(store, pipeline)
        yield
        app.state.runner.join(timeout=5)
        store.close()

    bearer = HTTPBearer(auto_error=False)

    def require_token(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if creds is None or not secrets.compare_digest(creds.credentials, settings.token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid token")

    app = FastAPI(title="SceneTIQ", lifespan=lifespan, dependencies=[Depends(require_token)])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.text_encoder = text_encoder

    @app.get("/health")
    def health(request: Request) -> HealthOut:
        return HealthOut(status="ok", job_running=request.app.state.runner.busy)

    @app.get("/options")
    def get_options() -> OptionsOut:
        return OptionsOut(
            min_views=settings.min_views,
            max_views=settings.max_views,
            upload_max_side=_UPLOAD_MAX_SIDE,
            upload_jpeg_quality=_UPLOAD_JPEG_QUALITY,
            query_top_k=_QUERY_TOP_K,
            query_max_top_k=_QUERY_MAX_TOP_K,
        )

    @app.post("/captures", status_code=status.HTTP_201_CREATED)
    def start_capture(request: Request, body: CaptureIn) -> CaptureOut:
        if not settings.min_views <= body.view_count <= settings.max_views:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"a Capture needs {settings.min_views}-{settings.max_views} images, "
                f"got {body.view_count}",
            )
        if request.app.state.runner.busy:
            raise HTTPException(status.HTTP_409_CONFLICT, "another job is running")
        return CaptureOut(capture_id=request.app.state.store.start_capture(body.view_count))

    # One URL for every View, so that browsers reuse a single cached CORS preflight.
    @app.post("/captures/{capture_id}/views", status_code=status.HTTP_204_NO_CONTENT)
    def add_view(
        request: Request,
        capture_id: Annotated[str, FastApiPath(pattern=_ID_PATTERN)],
        index: Annotated[int, Form(ge=0)],
        image: Annotated[UploadFile, File()],
    ) -> None:
        store: SceneStore = request.app.state.store
        filename = image.filename or ""
        try:
            view_count = store.capture_view_count(capture_id)
            if index >= view_count:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    f"View index {index} is outside this Capture of {view_count} Views",
                )
            data = image.file.read()
            _validate_image(filename, data)
            store.save_view(capture_id, index, PurePath(filename).suffix.lower(), data)
            received = store.received_view_count(capture_id)
            report_progress(UploadProgress(capture_id, received, view_count))
        except UnknownCaptureError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Capture") from exc

    @app.post("/scenes", status_code=status.HTTP_201_CREATED)
    def create_scene(request: Request, body: SceneIn) -> SceneCreatedOut:
        runner: JobRunner = request.app.state.runner
        store: SceneStore = request.app.state.store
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

    @app.get("/jobs/{job_id}")
    def get_job(request: Request, job_id: str) -> JobOut:
        store: SceneStore = request.app.state.store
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
            cancel_requested=request.app.state.runner.cancel_requested(job_id)
            and record.status in (JobStatus.QUEUED, JobStatus.RUNNING),
            stages=_stage_timings(events, record.finished_at),
            notes=[
                NoteOut(at=e.at, stage=e.stage, message=e.message)
                for e in events
                if e.kind is JobEventKind.NOTE
            ],
        )

    @app.post("/jobs/{job_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
    def cancel_job(request: Request, job_id: str) -> CancelOut:
        record = request.app.state.store.get_job(job_id)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown job")
        unfinished = record.status in (JobStatus.QUEUED, JobStatus.RUNNING)
        if not unfinished:
            raise HTTPException(status.HTTP_409_CONFLICT, f"job is {record.status.value}")
        if not request.app.state.runner.cancel(job_id):
            raise HTTPException(status.HTTP_409_CONFLICT, "job is already finishing")
        return CancelOut(job_id=job_id, status="cancelling")

    @app.get("/scenes")
    def list_scenes(request: Request) -> list[SceneOut]:
        return [_scene_summary(r) for r in request.app.state.store.list_scenes()]

    @app.delete("/scenes/{scene_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_scene(request: Request, scene_id: str) -> None:
        store: SceneStore = request.app.state.store
        record = store.get_scene(scene_id)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Scene")
        if record.status in (JobStatus.QUEUED, JobStatus.RUNNING):
            raise HTTPException(status.HTTP_409_CONFLICT, "Scene job still running")
        store.delete_scene(scene_id)

    @app.get("/scenes/{scene_id}/points", response_class=FileResponse, responses=_BINARY)
    def get_points(request: Request, scene_id: str) -> FileResponse:
        directory = _ready_reconstruction_dir(request.app.state.store, scene_id)
        return FileResponse(directory / POINTS_FILE, media_type="application/octet-stream")

    @app.get("/scenes/{scene_id}/instance-ids", response_class=FileResponse, responses=_BINARY)
    def get_instance_ids(request: Request, scene_id: str) -> FileResponse:
        directory = _ready_reconstruction_dir(request.app.state.store, scene_id)
        return FileResponse(directory / INSTANCE_IDS_FILE, media_type="application/octet-stream")

    @app.get("/scenes/{scene_id}/instances")
    def get_instances(request: Request, scene_id: str) -> list[InstanceOut]:
        directory = _ready_reconstruction_dir(request.app.state.store, scene_id)
        return [
            InstanceOut(
                instance_id=inst.instance_id,
                centroid=inst.centroid.tolist(),
                bbox_min=inst.bbox_min.tolist(),
                bbox_max=inst.bbox_max.tolist(),
                name=None if inst.caption is None else inst.caption.name,
            )
            for inst in load_instances(directory)
        ]

    @app.post("/scenes/{scene_id}/query")
    def query_scene(request: Request, scene_id: str, body: QueryIn) -> QueryOut:
        directory = _ready_reconstruction_dir(request.app.state.store, scene_id)
        text = body.text.strip()
        if not text:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Query text is empty")
        top_k = _QUERY_TOP_K if body.top_k is None else body.top_k
        if not 1 <= top_k <= _QUERY_MAX_TOP_K:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"top_k must be 1-{_QUERY_MAX_TOP_K}, got {top_k}",
            )
        instances = load_instances(directory)
        # A Scene where no Instance got a Caption has no Caption ranking: skip encoding.
        captioned = any(inst.caption_embeddings for inst in instances)

        def rank(wanted: QueryObject, top_k: int | None, score_ratio: float | None) -> list[Match]:
            return run_query(
                instances,
                text_encoder.encode(wanted.phrase),
                top_k,
                score_ratio,
                caption_encoder.encode_query(wanted.phrase) if captioned else None,
                wanted.aspects,
                phrase=wanted.phrase,
            )

        # Only a parse failure the parser reports falls back; any other exception is a bug.
        parsed: ParsedQuery | None = None
        try:
            parsed = query_parser.parse(text)
        except QueryParseError as exc:
            _query_logger.warning("query parse failed, answered as a plain Query: %s", exc)
        try:
            matches = None
            if parsed is not None and parsed.constraints:
                matches = run_spatial_query(instances, parsed, lambda o, k: rank(o, k, None), top_k)
            relations_applied = matches is not None
            if matches is None:  # no Relation, no valid assignment or no parse: plain Query
                matches = rank(_plain_object(text, parsed), top_k, _QUERY_SCORE_RATIO)
        except MissingEmbeddingsError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        return QueryOut(
            matches=[
                MatchOut(
                    instance_id=m.instance_id,
                    score=m.score,
                    image_score=m.image_score,
                    caption_score=m.caption_score,
                    caption_aspect=m.caption_aspect,
                    anchors=[
                        AnchorOut(instance_id=a.instance_id, phrase=a.phrase) for a in m.anchors
                    ],
                )
                for m in matches
            ],
            relations_applied=relations_applied,
            relations_stated=parsed is not None and bool(parsed.constraints),
            unsupported=[] if parsed is None else list(parsed.unsupported),
            parse_failed=parsed is None,
        )

    return app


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
    capture_id: str = Field(pattern=_ID_PATTERN)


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


def _plain_object(text: str, parsed: ParsedQuery | None) -> QueryObject:
    if parsed is None or (len(parsed.objects) > 1 and not parsed.constraints):
        return QueryObject("a", text)
    return next(o for o in parsed.objects if o.object_id == parsed.target)


def _ready_reconstruction_dir(store: SceneStore, scene_id: str) -> Path:
    record = store.get_scene(scene_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Scene")
    if record.status is not JobStatus.SUCCEEDED:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Scene is not ready: its job is {record.status.value}",
        )
    return store.reconstruction_dir(scene_id)


def _stage_timings(events: list[JobEvent], finished_at: str | None) -> list[StageOut]:
    starts = [e for e in events if e.kind is JobEventKind.STAGE and e.stage is not None]
    # A Stage ends when the next one starts; the last one when the job ends.
    ends = [e.at for e in starts[1:]] + [finished_at][: len(starts)]
    return [
        StageOut(stage=e.stage or "", started_at=e.at, finished_at=end)
        for e, end in zip(starts, ends, strict=True)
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


def _validate_image(filename: str, data: bytes) -> None:
    expected = _ALLOWED_FORMATS.get(PurePath(filename).suffix.lower())
    if expected is None:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{filename!r} is not a JPG or PNG file"
        )
    try:
        with Image.open(io.BytesIO(data)) as img:
            # Phones write JPEGs with embedded pictures, which Pillow reports as MPO.
            actual = "JPEG" if img.format == "MPO" else img.format
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{filename!r} is not a readable image"
        ) from exc
    if actual != expected:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{filename!r} is not a valid {expected} file"
        )
