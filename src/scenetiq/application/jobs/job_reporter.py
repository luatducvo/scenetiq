from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from loguru import logger

from scenetiq.application.repositories import JobRepository
from scenetiq.domain.job import JobCancelledError, Stage


class StoreJobReporter:
    def __init__(self, jobs: JobRepository, job_id: str, cancel: threading.Event) -> None:
        self._jobs = jobs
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
        self._jobs.start_stage(self._job_id, stage.value)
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
        self._jobs.add_note(self._job_id, message)
        logger.info("Note: {}", message)
