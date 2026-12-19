from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Protocol

from loguru import logger

from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobCancelledError, JobReporter, JobStatus, Stage
from scenetiq.domain.reconstruction import Reconstruction
from scenetiq.domain.scene_record import SceneRecord
from scenetiq.storage.scene_store import SceneStore


class JobBusyError(RuntimeError): ...


class Pipeline(Protocol):
    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction: ...


class JobRunner:
    def __init__(self, store: SceneStore, pipeline: Pipeline) -> None:
        self._store = store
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
                raise JobBusyError("another job is running")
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
        store = self._store
        with self._lock:
            cancel = self._cancel
        reporter = _JobReporter(store, record.job_id, cancel)
        outcome, error = JobStatus.FAILED, "job ended unexpectedly"
        started = time.monotonic()
        logger.info("Job started: {} Views", len(capture.views))
        try:
            store.start_job(record.job_id)
            reconstruction = self._pipeline.run(capture, reporter)
            reporter.checkpoint()
            reporter.close_stage()
            store.save_reconstruction(record.scene_id, reconstruction)
            outcome, error = JobStatus.SUCCEEDED, None
            logger.success("Job succeeded in {:.1f}s", time.monotonic() - started)
        except JobCancelledError:
            store.discard_scene_data(record.scene_id)
            outcome, error = JobStatus.CANCELLED, None
            logger.info("Job cancelled at Stage {}", reporter.current_stage)
        except Exception as exc:
            error = str(exc) or repr(exc)
            logger.exception("Job failed at Stage {}: {}", reporter.current_stage, error)
        finally:
            self.release()
            store.finish_job(record.job_id, outcome, error=error)


class _JobReporter:
    def __init__(self, store: SceneStore, job_id: str, cancel: threading.Event) -> None:
        self._store = store
        self._job_id = job_id
        self._cancel = cancel
        self._stage: Stage | None = None
        self._stage_started = 0.0

    @property
    def current_stage(self) -> str:
        return "-" if self._stage is None else self._stage.value

    def stage(self, stage: Stage) -> None:
        self.checkpoint()
        self.close_stage()
        self._store.start_stage(self._job_id, stage.value)
        self._stage, self._stage_started = stage, time.monotonic()
        logger.info("Stage {} started", stage.value)

    def close_stage(self) -> None:
        if self._stage is not None:
            elapsed = time.monotonic() - self._stage_started
            logger.info("Stage {} finished in {:.1f}s", self._stage.value, elapsed)
            self._stage = None

    def checkpoint(self) -> None:
        if self._cancel.is_set():
            raise JobCancelledError(self._job_id)

    def progress(self, total: int) -> Callable[[], None]:
        stage, started = self.current_stage, time.monotonic()
        every = max(1, math.ceil(total / 10))
        calls = 0

        def tick() -> None:
            nonlocal calls
            self.checkpoint()
            done, calls = calls, calls + 1
            if done == 0:
                return
            elapsed = time.monotonic() - started
            left = elapsed / done * (total - done)
            text = "{} {}/{} ({:.0%}), {:.0f}s elapsed, ~{:.0f}s left"
            level = "INFO" if done % every == 0 else "DEBUG"
            logger.log(level, text, stage, done, total, done / total, elapsed, left)

        return tick

    def note(self, message: str) -> None:
        self._store.add_note(self._job_id, message)
        logger.info("Note: {}", message)
