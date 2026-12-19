from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol

from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobReporter, JobStatus
from scenetiq.domain.reconstruction import Reconstruction


class Pipeline(Protocol):
    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction: ...


class ModelParking(Protocol):
    def parked(self) -> AbstractContextManager[None]: ...


class JobStore(Protocol):
    def start_job(self, job_id: str) -> None: ...

    def finish_job(self, job_id: str, status: JobStatus, error: str | None = None) -> None: ...

    def start_stage(self, job_id: str, stage: str) -> None: ...

    def add_note(self, job_id: str, message: str) -> None: ...

    def set_instance_count(self, scene_id: str, count: int) -> None: ...


class JobOutput(Protocol):
    def save_reconstruction(self, scene_id: str, reconstruction: Reconstruction) -> None: ...

    def delete_scene(self, scene_id: str) -> None: ...
