from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import Float64Array, FloatArray
from scenetiq.domain.capture import View
from scenetiq.domain.job import JobReporter
from scenetiq.domain.scene_geometry import SceneGeometry, ViewData


class UpEstimator(Protocol):
    def estimate(
        self, images: npt.NDArray[np.uint8], focals: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]: ...


@dataclass(frozen=True)
class PlaneCandidate:
    normal: Float64Array
    fraction: float


class PlaneFinder(Protocol):
    def find(self, points: FloatArray, min_fraction: float) -> list[PlaneCandidate]: ...


class Reconstructor(Protocol):
    def reconstruct(self, views: list[View]) -> ViewData: ...


class ReconstructionMethod(Protocol):
    def run(self, views: list[View], reporter: JobReporter) -> SceneGeometry: ...
