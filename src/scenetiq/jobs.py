from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from scenetiq.domain.jobs import JobCancelledError, JobStatus
from scenetiq.domain.scene import Capture, SceneRecord, Stage
from scenetiq.storage.scene_store import SceneStore

if TYPE_CHECKING:
    from scenetiq.pipeline.model_pipeline import ModelPipeline


class JobBusyError(RuntimeError): ...


class JobRunner:
    def __init__(self, store: SceneStore, pipeline: ModelPipeline) -> None:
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
        store = self._store
        with self._lock:
            cancel = self._cancel
        reporter = _JobReporter(store, record.job_id, cancel)
        outcome, error = JobStatus.FAILED, "job ended unexpectedly"
        try:
            store.start_job(record.job_id)
            reconstruction = self._pipeline.run(capture, reporter)
            # A cancellation during the last Stage still wins; once saving starts, it cannot.
            reporter.checkpoint()
            store.save_reconstruction(record.scene_id, reconstruction)
            outcome, error = JobStatus.SUCCEEDED, None
        except JobCancelledError:
            store.discard_scene_data(record.scene_id)
            outcome, error = JobStatus.CANCELLED, None
        except Exception as exc:
            error = str(exc) or repr(exc)
        finally:
            # A client that sees the final status may start the next job at once: free the
            # slot first, and publish the status last.
            self.release()
            store.finish_job(record.job_id, outcome, error=error)


class _JobReporter:
    def __init__(self, store: SceneStore, job_id: str, cancel: threading.Event) -> None:
        self._store = store
        self._job_id = job_id
        self._cancel = cancel

    def stage(self, stage: Stage) -> None:
        self.checkpoint()
        self._store.start_stage(self._job_id, stage.value)

    def checkpoint(self) -> None:
        if self._cancel.is_set():
            raise JobCancelledError(self._job_id)

    def note(self, message: str) -> None:
        self._store.add_note(self._job_id, message)
