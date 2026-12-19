import shutil
import uuid
from pathlib import Path

from scenetiq.application.errors import UnknownCaptureError

_TEMP_SUFFIX = ".tmp"


class FileCaptureRepository:
    def __init__(self, root: Path) -> None:
        self._root = root / "captures"

    def start_capture(self, view_count: int) -> str:
        shutil.rmtree(self._root, ignore_errors=True)
        capture_id = uuid.uuid4().hex
        self._views_dir(capture_id).mkdir(parents=True)
        (self._root / capture_id / "view_count").write_text(str(view_count))
        return capture_id

    def view_count(self, capture_id: str) -> int:
        try:
            return int((self._root / capture_id / "view_count").read_text())
        except FileNotFoundError as exc:
            raise UnknownCaptureError from exc

    def received_view_count(self, capture_id: str) -> int:
        directory = self._views_dir(capture_id)
        if not directory.is_dir():
            raise UnknownCaptureError
        return len(_view_paths(directory))

    def save_view(self, capture_id: str, index: int, suffix: str, data: bytes) -> None:
        views = self._views_dir(capture_id)
        try:
            temp = views / f"{uuid.uuid4().hex}{_TEMP_SUFFIX}"
            temp.write_bytes(data)
            for earlier in views.glob(f"{index:04d}.*"):
                earlier.unlink(missing_ok=True)
            temp.replace(views / f"{index:04d}{suffix}")
        except FileNotFoundError as exc:
            raise UnknownCaptureError from exc

    def move_views(self, capture_id: str, target: Path) -> list[Path]:
        staged = self._views_dir(capture_id)
        if not staged.is_dir():
            raise UnknownCaptureError
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(staged, target)
        shutil.rmtree(self._root / capture_id, ignore_errors=True)
        return _view_paths(target)

    def _views_dir(self, capture_id: str) -> Path:
        return self._root / capture_id / "views"


def _view_paths(directory: Path) -> list[Path]:
    views = (p for p in directory.iterdir() if p.suffix != _TEMP_SUFFIX)
    return sorted(views, key=lambda p: int(p.stem))
