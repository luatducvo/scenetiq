import uuid
from datetime import UTC, datetime
from pathlib import Path

from scenetiq.application.errors import InvalidRequestError
from scenetiq.application.jobs.job_runner import JobRunner
from scenetiq.application.repositories import (
    CaptureRepository,
    ReconstructionRepository,
    SceneRepository,
)
from scenetiq.domain.capture import Capture, View
from scenetiq.domain.job import JobStatus
from scenetiq.domain.scene_record import SceneRecord


class CreateScene:
    def __init__(
        self,
        scenes: SceneRepository,
        captures: CaptureRepository,
        reconstructions: ReconstructionRepository,
        runner: JobRunner,
        view_stride: int,
    ) -> None:
        self._scenes = scenes
        self._captures = captures
        self._reconstructions = reconstructions
        self._runner = runner
        self._view_stride = view_stride

    def run(self, name: str, capture_id: str) -> SceneRecord:
        view_count = self._captures.view_count(capture_id)
        received = self._captures.received_view_count(capture_id)
        if received != view_count:
            raise InvalidRequestError(
                f"received only {received} of this Capture's {view_count} Views"
            )
        self._runner.reserve()
        try:
            record, paths = self._add_scene(name, capture_id)
        except BaseException:
            self._runner.release()
            raise
        views = [View(path=p) for p in paths[:: self._view_stride]]
        self._runner.start(record, Capture(views=views))
        return record

    def _add_scene(self, name: str, capture_id: str) -> tuple[SceneRecord, list[Path]]:
        record = SceneRecord(
            scene_id=uuid.uuid4().hex,
            job_id=uuid.uuid4().hex,
            name=name,
            created_at=datetime.now(UTC).isoformat(),
            status=JobStatus.QUEUED,
            stage=None,
            error=None,
        )
        self._scenes.add_scene(record)
        try:
            paths = self._captures.move_views(
                capture_id, self._reconstructions.views_dir(record.scene_id)
            )
        except BaseException:
            self._scenes.delete_scene(record.scene_id)
            self._reconstructions.delete_scene(record.scene_id)
            raise
        return record, paths
