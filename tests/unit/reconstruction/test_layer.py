from pathlib import Path

import numpy as np
import pytest

from scenetiq.domain.camera import Camera
from scenetiq.domain.capture import View
from scenetiq.domain.job import Stage
from scenetiq.domain.scene_geometry import ViewData
from scenetiq.reconstruction import alignment
from scenetiq.reconstruction.layer import VOXEL_SIZE, ReconstructionLayer
from tests.support.fakes import FakeReporter, FakeUpEstimator


class FakeReconstructor:
    def __init__(self, data: ViewData) -> None:
        self.data = data
        self.calls: list[list[View]] = []

    def reconstruct(self, views: list[View]) -> ViewData:
        self.calls.append(views)
        return self.data


def _data() -> ViewData:
    camera = Camera(
        np.eye(4, dtype=np.float32),
        np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 5.0], [0.0, 0.0, 1.0]], np.float32),
        10,
        10,
    )
    return ViewData(
        np.full((2, 10, 10, 3), 90, np.uint8),
        np.full((2, 10, 10), 2.0, np.float32),
        [camera, camera],
    )


def test_reconstruction_layer_runs_the_three_stages_and_returns_a_point_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(alignment, "find_planes", lambda _: [])
    reporter = FakeReporter()
    reconstructor = FakeReconstructor(_data())
    method = ReconstructionLayer(reconstructor, FakeUpEstimator([[0.0, -1.0, 0.0]] * 2))
    views = [View(Path("a.jpg")), View(Path("b.jpg"))]
    scene = method.run(views, reporter)
    assert reporter.stages == [Stage.RECONSTRUCTING, Stage.FUSING, Stage.ALIGNING]
    assert reconstructor.calls == [views]
    assert scene.triangles.shape == (0, 3)
    assert len(scene.points) > 0
    assert scene.point_spacing == VOXEL_SIZE == 0.015
    assert scene.gravity_aligned


def test_an_unaligned_scene_is_noted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(alignment, "find_planes", lambda _: [])
    reporter = FakeReporter()
    method = ReconstructionLayer(
        FakeReconstructor(_data()), FakeUpEstimator([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    scene = method.run([View(Path("a.jpg")), View(Path("b.jpg"))], reporter)
    assert not scene.gravity_aligned
    assert any("could not be aligned" in note for note in reporter.notes)
