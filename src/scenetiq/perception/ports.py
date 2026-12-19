from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from scenetiq.domain.instance_map import InstanceMap, ViewMasks
from scenetiq.domain.job import JobReporter
from scenetiq.domain.scene_geometry import SceneGeometry, ViewData


class Masker(Protocol):
    def masks_for(
        self, view_data: ViewData, image_paths: Sequence[Path], checkpoint: Callable[[], None]
    ) -> list[ViewMasks]: ...


class PerceptionMethod(Protocol):
    def run(
        self, scene: SceneGeometry, image_paths: Sequence[Path], reporter: JobReporter
    ) -> InstanceMap: ...
