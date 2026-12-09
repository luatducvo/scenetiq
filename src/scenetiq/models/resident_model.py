import threading
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import Protocol


class Parkable(Protocol):
    def parked(self) -> AbstractContextManager[None]: ...


class ResidentModel[T]:
    def __init__(self, load: Callable[[], T], move: Callable[[T, str], None] | None = None) -> None:
        self._load = load
        self._move = move
        self._loaded: T | None = None
        self._lock = threading.Lock()

    @contextmanager
    def use(self) -> Generator[T]:
        with self._lock:
            if self._loaded is None:
                self._loaded = self._load()
            yield self._loaded

    @contextmanager
    def parked(self) -> Generator[None]:
        with self._lock:
            loaded = self._loaded
            if loaded is None or self._move is None:
                yield
                return
            self._move(loaded, "cpu")
            try:
                yield
            finally:
                self._move(loaded, "cuda")


@contextmanager
def all_parked(models: tuple[Parkable, ...]) -> Generator[None]:
    with ExitStack() as stack:
        for model in models:
            stack.enter_context(model.parked())
        yield
