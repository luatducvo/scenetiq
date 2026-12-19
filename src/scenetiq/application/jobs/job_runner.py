from __future__ import annotations

import threading
import time

from loguru import logger

from scenetiq.application.errors import JobBusyError
from scenetiq.application.jobs.job_reporter import StoreJobReporter
from scenetiq.application.jobs.ports import Pipeline
from scenetiq.application.repositories import JobRepository, ReconstructionRepository
from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobCancelledError, JobStatus
from scenetiq.domain.scene_record import SceneRecord


class JobRunner:
    def __init__(
        self, jobs: JobRepository, reconstructions: ReconstructionRepository, pipeline: Pipeline
    ) -> None:
        self._jobs = jobs
        self._reconstructions = reconstructions
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self._active = False
        self._thread: threading.Thread | None = None
        self._job_id: str | None = None
        self._cancel = threading.Event()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._active

    def reserve(self) -> None:
        with self._lock:
            if self._active:
                raise JobBusyError
            self._active = True

    def release(self) -> None:
        with self._lock:
            self._active = False

    def start(self, record: SceneRecord, capture: Capture) -> None:
        thread = threading.Thread(
            target=self._run, args=(record, capture), name=f"job-{record.job_id}", daemon=True
        )
        with self._lock:
            self._thread = thread
            self._job_id = record.job_id
            self._cancel = threading.Event()
        thread.start()

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if self._job_id != job_id:
                return False
            if self._cancel.is_set():
                return True
            if not self._active:
                return False
            self._cancel.set()
            return True

    def cancel_requested(self, job_id: str) -> bool:
        with self._lock:
            return self._job_id == job_id and self._cancel.is_set()

    def join(self, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self, record: SceneRecord, capture: Capture) -> None:
        with logger.contextualize(job_id=record.job_id, scene_id=record.scene_id):
            self._run_job(record, capture)

    def _run_job(self, record: SceneRecord, capture: Capture) -> None:
        jobs = self._jobs
        with self._lock:
            cancel = self._cancel
        reporter = StoreJobReporter(jobs, record.job_id, cancel)
        outcome, error = JobStatus.FAILED, "job ended unexpectedly"
        started = time.monotonic()
        logger.info("Job started: {} Views", len(capture.views))
        try:
            jobs.start_job(record.job_id)
            reconstruction = self._pipeline.run(capture, reporter)
            reporter.checkpoint()
            reporter.close_stage()
            self._reconstructions.save_reconstruction(record.scene_id, reconstruction)
            jobs.set_instance_count(record.scene_id, len(reconstruction.instances))
            outcome, error = JobStatus.SUCCEEDED, None
            logger.success("Job succeeded in {:.1f}s", time.monotonic() - started)
        except JobCancelledError:
            self._reconstructions.delete_scene(record.scene_id)
            outcome, error = JobStatus.CANCELLED, None
            logger.info("Job cancelled at Stage {}", reporter.current_stage)
        except Exception as exc:
            error = str(exc) or repr(exc)
            logger.exception("Job failed at Stage {}: {}", reporter.current_stage, error)
        finally:
            self.release()
            jobs.finish_job(record.job_id, outcome, error=error)
