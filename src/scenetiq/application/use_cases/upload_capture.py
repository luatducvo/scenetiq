import io
from pathlib import PurePath
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from scenetiq.application.errors import (
    InvalidRequestError,
    JobBusyError,
    UnsupportedPhotoError,
)
from scenetiq.application.jobs.job_runner import JobRunner
from scenetiq.application.repositories import CaptureRepository

_ALLOWED_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


class StartCapture:
    def __init__(
        self, captures: CaptureRepository, runner: JobRunner, min_views: int, max_views: int
    ) -> None:
        self._captures = captures
        self._runner = runner
        self._min_views = min_views
        self._max_views = max_views

    def run(self, view_count: int) -> str:
        if not self._min_views <= view_count <= self._max_views:
            raise InvalidRequestError(
                f"a Capture needs {self._min_views}-{self._max_views} images, got {view_count}"
            )
        if self._runner.busy:
            raise JobBusyError
        return self._captures.start_capture(view_count)


class AddView:
    def __init__(self, captures: CaptureRepository) -> None:
        self._captures = captures

    def run(self, capture_id: str, index: int, filename: str, photo: BinaryIO) -> None:
        view_count = self._captures.view_count(capture_id)
        if index >= view_count:
            raise InvalidRequestError(
                f"View index {index} is outside this Capture of {view_count} Views"
            )
        data = photo.read()
        _validate_photo(filename, data)
        self._captures.save_view(capture_id, index, PurePath(filename).suffix.lower(), data)


def _validate_photo(filename: str, data: bytes) -> None:
    expected = _ALLOWED_FORMATS.get(PurePath(filename).suffix.lower())
    if expected is None:
        raise UnsupportedPhotoError(f"{filename!r} is not a JPG or PNG file")
    try:
        with Image.open(io.BytesIO(data)) as img:
            actual = "JPEG" if img.format == "MPO" else img.format
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise UnsupportedPhotoError(f"{filename!r} is not a readable image") from exc
    if actual != expected:
        raise UnsupportedPhotoError(f"{filename!r} is not a valid {expected} file")
