from fastapi import APIRouter

from scenetiq.api.dependencies import RunnerDep, SettingsDep
from scenetiq.api.schemas import HealthOut, OptionsOut
from scenetiq.query.answer import QUERY_MAX_TOP_K, QUERY_TOP_K

# The browser shrinks and re-encodes every photo to these before upload.
_UPLOAD_MAX_SIDE = 2048
_UPLOAD_JPEG_QUALITY = 0.9

router = APIRouter()


@router.get("/health")
def health(runner: RunnerDep) -> HealthOut:
    return HealthOut(status="ok", job_running=runner.busy)


@router.get("/options")
def get_options(settings: SettingsDep) -> OptionsOut:
    return OptionsOut(
        min_views=settings.min_views,
        max_views=settings.max_views,
        upload_max_side=_UPLOAD_MAX_SIDE,
        upload_jpeg_quality=_UPLOAD_JPEG_QUALITY,
        query_top_k=QUERY_TOP_K,
        query_max_top_k=QUERY_MAX_TOP_K,
    )
