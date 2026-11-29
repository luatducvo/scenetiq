import io
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi import Path as FastApiPath
from PIL import Image, UnidentifiedImageError

from scenetiq.api.dependencies import RunnerDep, SettingsDep, StoreDep
from scenetiq.api.schemas import ID_PATTERN, CaptureIn, CaptureOut
from scenetiq.storage.scene_store import UnknownCaptureError

_ALLOWED_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}

router = APIRouter()


@router.post("/captures", status_code=status.HTTP_201_CREATED)
def start_capture(
    body: CaptureIn, settings: SettingsDep, store: StoreDep, runner: RunnerDep
) -> CaptureOut:
    if not settings.min_views <= body.view_count <= settings.max_views:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"a Capture needs {settings.min_views}-{settings.max_views} images, "
            f"got {body.view_count}",
        )
    if runner.busy:
        raise HTTPException(status.HTTP_409_CONFLICT, "another job is running")
    return CaptureOut(capture_id=store.start_capture(body.view_count))


# One URL for every View, so that browsers reuse a single cached CORS preflight.
@router.post("/captures/{capture_id}/views", status_code=status.HTTP_204_NO_CONTENT)
def add_view(
    store: StoreDep,
    capture_id: Annotated[str, FastApiPath(pattern=ID_PATTERN)],
    index: Annotated[int, Form(ge=0)],
    image: Annotated[UploadFile, File()],
) -> None:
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
    except UnknownCaptureError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown Capture") from exc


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
