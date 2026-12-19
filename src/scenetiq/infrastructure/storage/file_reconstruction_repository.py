import shutil
from pathlib import Path

from scenetiq.domain.camera import Viewer
from scenetiq.domain.instance import Instance
from scenetiq.domain.reconstruction import Reconstruction
from scenetiq.infrastructure.storage.scene_directory import (
    INSTANCE_IDS_FILE,
    POINTS_FILE,
    load_crop,
    load_instances,
    load_viewers,
    save_reconstruction,
)


class FileReconstructionRepository:
    def __init__(self, root: Path) -> None:
        self._root = root / "scenes"

    def views_dir(self, scene_id: str) -> Path:
        return self._root / scene_id / "views"

    def points_path(self, scene_id: str) -> Path:
        return self._reconstruction_dir(scene_id) / POINTS_FILE

    def instance_ids_path(self, scene_id: str) -> Path:
        return self._reconstruction_dir(scene_id) / INSTANCE_IDS_FILE

    def save_reconstruction(self, scene_id: str, reconstruction: Reconstruction) -> None:
        save_reconstruction(self._reconstruction_dir(scene_id), reconstruction)

    def load_instances(self, scene_id: str) -> list[Instance]:
        return load_instances(self._reconstruction_dir(scene_id))

    def load_viewers(self, scene_id: str) -> list[Viewer]:
        return load_viewers(self._reconstruction_dir(scene_id))

    def load_crop(self, scene_id: str, instance_id: int) -> bytes | None:
        return load_crop(self._reconstruction_dir(scene_id), instance_id)

    def delete_scene(self, scene_id: str) -> None:
        shutil.rmtree(self._root / scene_id, ignore_errors=True)

    def _reconstruction_dir(self, scene_id: str) -> Path:
        return self._root / scene_id / "reconstruction"
