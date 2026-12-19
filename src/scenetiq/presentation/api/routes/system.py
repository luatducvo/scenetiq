from fastapi import APIRouter

from scenetiq.presentation.api.dependencies import BackendDep, SettingsDep
from scenetiq.presentation.api.schemas import HealthOut, OptionsOut

_UPLOAD_MAX_SIDE = 2048
_UPLOAD_JPEG_QUALITY = 0.9

router = APIRouter()


@router.get("/health")
def health(backend: BackendDep) -> HealthOut:
    return HealthOut(status="ok", job_running=backend.runner.busy)


@router.get("/options")
def get_options(settings: SettingsDep) -> OptionsOut:
    return OptionsOut(
        min_views=settings.min_views,
        max_views=settings.max_views,
        upload_max_side=_UPLOAD_MAX_SIDE,
        upload_jpeg_quality=_UPLOAD_JPEG_QUALITY,
    )
