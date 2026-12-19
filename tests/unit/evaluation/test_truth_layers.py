from pathlib import Path

import numpy as np

from scenetiq.domain.camera import Camera
from scenetiq.domain.capture import View
from scenetiq.domain.job import Stage
from scenetiq.domain.scene_geometry import ViewData
from scenetiq.evaluation.truth_layers import TruthPerception, TruthReconstruction
from tests.support.fakes import FakeReporter

VERTICES = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]])
TRIANGLES = np.array([[0, 1, 2], [0, 1, 3]])


class FakeReconstructor:
    def reconstruct(self, views: list[View]) -> ViewData:
        camera = Camera(np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32), 4, 4)
        return ViewData(np.zeros((1, 4, 4, 3), np.uint8), np.ones((1, 4, 4), np.float32), [camera])


def test_truth_reconstruction_returns_the_mesh_in_conventional_up() -> None:
    reporter = FakeReporter()
    method = TruthReconstruction(
        FakeReconstructor(), VERTICES, np.zeros((4, 3), np.uint8), TRIANGLES
    )
    scene = method.run([View(Path("a.jpg"))], reporter)
    assert reporter.stages == [Stage.RECONSTRUCTING]
    np.testing.assert_allclose(scene.points[3], [0.0, -1.0, 0.0], atol=1e-6)
    assert len(scene.triangles) == 2
    assert scene.gravity_aligned


def test_truth_perception_returns_the_given_instances_without_stages() -> None:
    reporter = FakeReporter()
    scene = TruthReconstruction(
        FakeReconstructor(), VERTICES, np.zeros((4, 3), np.uint8), TRIANGLES
    ).run([View(Path("a.jpg"))], FakeReporter())
    result = TruthPerception([2, -1, 2, 5]).run(scene, [], reporter)
    assert reporter.stages == []
    assert result.instance_ids.tolist() == [2, -1, 2, 5]
    assert result.confidences == {2: 1.0, 5: 1.0}
