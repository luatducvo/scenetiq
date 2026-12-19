from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Stage(StrEnum):
    RECONSTRUCTING = "reconstructing"
    FUSING = "fusing"
    ALIGNING = "aligning"
    MASKING = "masking"
    MERGING = "merging"
    EMBEDDING = "embedding"
    CAPTIONING = "captioning"


class JobCancelledError(Exception): ...


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobEventKind(StrEnum):
    STAGE = "stage"
    NOTE = "note"


@dataclass(frozen=True)
class JobEvent:
    at: str
    kind: JobEventKind
    stage: str | None
    message: str


class JobReporter(Protocol):
    def stage(self, stage: Stage) -> None: ...

    def checkpoint(self) -> None: ...

    def progress(self, total: int) -> Callable[[], None]: ...

    def note(self, message: str) -> None: ...
