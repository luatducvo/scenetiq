from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Viewer, camera_viewer
from scenetiq.domain.instance import Aspect, Caption, Instance
from scenetiq.domain.reconstruction import Reconstruction
from scenetiq.infrastructure.storage.ply_codec import decode_ply, encode_ply
from scenetiq.infrastructure.storage.viewer_cloud_codec import encode_viewer_cloud

POINTS_FILE = "points.ply"
INSTANCE_IDS_FILE = "instance_ids.bin"
VIEWER_CLOUD_FILE = "viewer_cloud.bin.gz"
INSTANCES_FILE = "instances.json"
EMBEDDINGS_FILE = "embeddings.npy"
CAPTION_EMBEDDINGS_FILE = "caption_embeddings.npy"
CAMERAS_FILE = "cameras.npz"
CROPS_DIR = "crops"


def save_reconstruction(directory: Path, reconstruction: Reconstruction) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / POINTS_FILE).write_bytes(encode_ply(reconstruction.points, reconstruction.colors))
    (directory / INSTANCE_IDS_FILE).write_bytes(reconstruction.instance_ids.astype("<i4").tobytes())
    (directory / VIEWER_CLOUD_FILE).write_bytes(
        encode_viewer_cloud(
            reconstruction.points, reconstruction.colors, reconstruction.instance_ids
        )
    )
    instances = reconstruction.instances
    (directory / INSTANCES_FILE).write_text(
        json.dumps(
            [
                {
                    "instance_id": inst.instance_id,
                    "centroid": inst.centroid.tolist(),
                    "bbox_min": inst.bbox_min.tolist(),
                    "bbox_max": inst.bbox_max.tolist(),
                    "caption": _caption_json(inst.caption),
                    "point_count": inst.point_count,
                    "confidence": inst.confidence,
                    "color": None if inst.color is None else list(inst.color),
                }
                for inst in instances
            ]
        )
    )
    if reconstruction.crops:
        crops = directory / CROPS_DIR
        crops.mkdir(exist_ok=True)
        for iid, data in reconstruction.crops.items():
            (crops / f"{iid}.jpg").write_bytes(data)
    if reconstruction.cameras:
        np.savez(
            directory / CAMERAS_FILE,
            cam_to_world=np.stack([c.cam_to_world for c in reconstruction.cameras]),
        )
    image_embeddings = [
        inst.image_embedding for inst in instances if inst.image_embedding is not None
    ]
    if instances and len(image_embeddings) == len(instances):
        np.save(directory / EMBEDDINGS_FILE, np.stack(image_embeddings).astype(np.float32))
    if instances:
        width = len(next(iter(instances[0].caption_embeddings.values())))
        stored = np.zeros((len(instances), len(Aspect), width), dtype=np.float32)
        for row, inst in enumerate(instances):
            for slot, aspect in enumerate(Aspect):
                if aspect in inst.caption_embeddings:
                    stored[row, slot] = inst.caption_embeddings[aspect]
        np.save(directory / CAPTION_EMBEDDINGS_FILE, stored)


def ensure_viewer_cloud(directory: Path) -> Path:
    path = directory / VIEWER_CLOUD_FILE
    if not path.exists():
        points, colors = decode_ply((directory / POINTS_FILE).read_bytes())
        instance_ids = np.frombuffer((directory / INSTANCE_IDS_FILE).read_bytes(), dtype="<i4")
        unfinished = directory / f"{VIEWER_CLOUD_FILE}.{uuid.uuid4().hex}"
        unfinished.write_bytes(encode_viewer_cloud(points, colors, instance_ids))
        unfinished.replace(path)
    return path


def load_instances(directory: Path) -> list[Instance]:
    rows = json.loads((directory / INSTANCES_FILE).read_text())
    if not rows:
        return []
    emb_path = directory / EMBEDDINGS_FILE
    embeddings = np.load(emb_path) if emb_path.exists() else None
    caption_embeddings = np.load(directory / CAPTION_EMBEDDINGS_FILE)
    instances = []
    for i, row in enumerate(rows):
        color = row["color"]
        instances.append(
            Instance(
                instance_id=int(row["instance_id"]),
                centroid=np.asarray(row["centroid"], dtype=np.float32),
                bbox_min=np.asarray(row["bbox_min"], dtype=np.float32),
                bbox_max=np.asarray(row["bbox_max"], dtype=np.float32),
                image_embedding=None if embeddings is None else embeddings[i],
                caption=_caption_from_json(row["caption"]),
                caption_embeddings=_description_embeddings(caption_embeddings[i]),
                point_count=int(row["point_count"]),
                confidence=float(row["confidence"]),
                color=None if color is None else (int(color[0]), int(color[1]), int(color[2])),
            )
        )
    return instances


def load_crop(directory: Path, instance_id: int) -> bytes | None:
    path = directory / CROPS_DIR / f"{int(instance_id)}.jpg"
    return path.read_bytes() if path.exists() else None


def load_viewers(directory: Path) -> list[Viewer]:
    path = directory / CAMERAS_FILE
    if not path.exists():
        return []
    with np.load(path) as stored:
        return [camera_viewer(pose) for pose in stored["cam_to_world"]]


def _description_embeddings(rows: np.ndarray) -> dict[Aspect, FloatArray]:
    return {aspect: rows[slot] for slot, aspect in enumerate(Aspect) if np.any(rows[slot])}


def _caption_json(caption: Caption) -> dict:
    return {
        "name": caption.name,
        "synonyms": list(caption.synonyms),
        **{aspect.value: caption.description(aspect) for aspect in Aspect},
    }


def _caption_from_json(raw: dict) -> Caption:
    return Caption(
        name=raw["name"],
        synonyms=tuple(raw["synonyms"]),
        **{aspect.value: raw[aspect.value] for aspect in Aspect},
    )
