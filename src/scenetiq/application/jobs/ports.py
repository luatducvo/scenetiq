from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol

from scenetiq.domain.capture import Capture
from scenetiq.domain.job import JobReporter
from scenetiq.domain.reconstruction import Reconstruction


class Pipeline(Protocol):
    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction: ...


class ModelParking(Protocol):
    def parked(self) -> AbstractContextManager[None]: ...
