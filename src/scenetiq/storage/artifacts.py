from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Viewer, camera_viewer
from scenetiq.domain.instance import Aspect, Caption, Instance, median_color
from scenetiq.domain.reconstruction import Reconstruction

POINTS_FILE = "points.ply"
INSTANCE_IDS_FILE = "instance_ids.bin"
INSTANCES_FILE = "instances.json"
EMBEDDINGS_FILE = "embeddings.npy"
CAPTION_EMBEDDINGS_FILE = "caption_embeddings.npy"
CAMERAS_FILE = "cameras.npz"
CROPS_DIR = "crops"

_VERTEX_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)


def encode_ply(points: FloatArray, colors: np.ndarray) -> bytes:
    vertices = np.empty(len(points), dtype=_VERTEX_DTYPE)
    vertices["x"], vertices["y"], vertices["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    return header.encode("ascii") + vertices.tobytes()


def decode_ply(data: bytes) -> tuple[FloatArray, np.ndarray]:
    marker = b"end_header\n"
    end = data.index(marker) + len(marker)
    vertices = np.frombuffer(data[end:], dtype=_VERTEX_DTYPE)
    points = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1)
    colors = np.stack([vertices["red"], vertices["green"], vertices["blue"]], axis=1)
    return points.astype(np.float32), colors.astype(np.uint8)


def save_reconstruction(directory: Path, reconstruction: Reconstruction) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / POINTS_FILE).write_bytes(encode_ply(reconstruction.points, reconstruction.colors))
    (directory / INSTANCE_IDS_FILE).write_bytes(reconstruction.instance_ids.astype("<i4").tobytes())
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
    with_embedding = [inst.embedding for inst in instances if inst.embedding is not None]
    if instances and len(with_embedding) == len(instances):
        np.save(directory / EMBEDDINGS_FILE, np.stack(with_embedding).astype(np.float32))
    if instances:
        width = len(next(iter(instances[0].caption_embeddings.values())))
        stored = np.zeros((len(instances), len(Aspect), width), dtype=np.float32)
        for row, inst in enumerate(instances):
            for slot, aspect in enumerate(Aspect):
                if aspect in inst.caption_embeddings:
                    stored[row, slot] = inst.caption_embeddings[aspect]
        np.save(directory / CAPTION_EMBEDDINGS_FILE, stored)


def load_instances(directory: Path) -> list[Instance]:
    rows = json.loads((directory / INSTANCES_FILE).read_text())
    if not rows:
        return []
    emb_path = directory / EMBEDDINGS_FILE
    embeddings = np.load(emb_path) if emb_path.exists() else None
    caption_embeddings = np.load(directory / CAPTION_EMBEDDINGS_FILE)
    colors = _stored_colors(directory) if any("color" not in row for row in rows) else {}
    instances = []
    for i, row in enumerate(rows):
        color = row["color"] if "color" in row else colors.get(int(row["instance_id"]))
        instances.append(
            Instance(
                instance_id=int(row["instance_id"]),
                centroid=np.asarray(row["centroid"], dtype=np.float32),
                bbox_min=np.asarray(row["bbox_min"], dtype=np.float32),
                bbox_max=np.asarray(row["bbox_max"], dtype=np.float32),
                embedding=None if embeddings is None else embeddings[i],
                caption=_caption_from_json(row["caption"]),
                caption_embeddings=_description_embeddings(caption_embeddings[i]),
                point_count=int(row.get("point_count", 0)),
                confidence=float(row.get("confidence", 1.0)),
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
        path = directory.parent / CAMERAS_FILE
    if not path.exists():
        return []
    with np.load(path) as stored:
        return [camera_viewer(pose) for pose in stored["cam_to_world"]]


def _stored_colors(directory: Path) -> dict[int, tuple[int, int, int] | None]:
    points_path, ids_path = directory / POINTS_FILE, directory / INSTANCE_IDS_FILE
    if not points_path.exists() or not ids_path.exists():
        return {}
    _, colors = decode_ply(points_path.read_bytes())
    ids = np.frombuffer(ids_path.read_bytes(), dtype="<i4")
    if len(ids) != len(colors):
        return {}
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    ends = np.r_[starts[1:], len(sorted_ids)]
    return {
        int(sorted_ids[s]): median_color(colors[order[s:e]])
        for s, e in zip(starts, ends, strict=True)
        if sorted_ids[s] >= 0
    }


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
