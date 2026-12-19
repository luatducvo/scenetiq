import threading
from collections.abc import Callable

import numpy as np

from scenetiq.domain.camera import Camera
from scenetiq.domain.capture import Capture
from scenetiq.domain.instance import Caption
from scenetiq.domain.job import JobReporter, Stage
from scenetiq.domain.reconstruction import Reconstruction
from tests.support.factories import make_instance, vector


def small_reconstruction() -> Reconstruction:
    pose = np.eye(4, dtype=np.float32)
    return Reconstruction(
        points=np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.float32),
        colors=np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8),
        instance_ids=np.array([0, 1, -1], dtype=np.int32),
        cameras=[Camera(pose, np.eye(3, dtype=np.float32), 4, 3)],
        instances=[
            make_instance(
                0,
                embedding=vector(1.0, 0.0),
                caption=Caption("chair", synonyms=("seat",), identity="A chair."),
            ),
            make_instance(
                1,
                (2.0, 0.0, 0.0),
                (3.0, 1.0, 1.0),
                embedding=vector(0.0, 1.0),
                caption=Caption("table", identity="A table."),
            ),
        ],
        crops={0: b"crop-0", 1: b"crop-1"},
    )


class FakePipeline:
    def __init__(self) -> None:
        self.captures: list[Capture] = []
        self.error: Exception | None = None
        self.blocking = False
        self.started = threading.Event()
        self.resume = threading.Event()
        self.result: Callable[[], Reconstruction] = small_reconstruction

    def run(self, capture: Capture, reporter: JobReporter) -> Reconstruction:
        self.captures.append(capture)
        reporter.stage(Stage.RECONSTRUCTING)
        reporter.note("Reconstructed.")
        self.started.set()
        if self.blocking:
            assert self.resume.wait(10)
        reporter.stage(Stage.MASKING)
        if self.error is not None:
            raise self.error
        return self.result()
