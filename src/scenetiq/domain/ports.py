from typing import Protocol

from scenetiq.domain.scene import Stage


class JobCancelledError(Exception): ...


class JobReporter(Protocol):
    def stage(self, stage: Stage) -> None: ...

    def checkpoint(self) -> None: ...

    def note(self, message: str) -> None: ...
