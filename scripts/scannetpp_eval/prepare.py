import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from scenetiq.evaluation.depth import mesh_consistent_depth
from scenetiq.evaluation.eval_query import EvalQuery
from scenetiq.evaluation.query_generation import build_queries
from scenetiq.evaluation.query_vocabulary import color_name
from scenetiq.evaluation.truth_relations import TruthObject

REPO = Path(__file__).resolve().parents[2]
CLASSES_FILE = REPO / "datasets" / "scannetpp" / "open3dis_classes.json"
DEPTH_SCALE = 1000.0
VISIBILITY_TOLERANCE = 0.1
MIN_INSTANCE_POINTS = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ScanNet++ scenes for evaluation")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--views", type=int, default=80)
    parser.add_argument("--negatives", type=int, default=5)
    parser.add_argument("--min-visible", type=float, default=0.3)
    parser.add_argument("--manual", type=Path, default=None)
    return parser.parse_args()


def evenly(count: int, wanted: int) -> list[int]:
    if count <= wanted:
        return list(range(count))
    return sorted({int(i) for i in np.linspace(0, count - 1, wanted).round()})


def load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64)


def to_byte_colors(colors: np.ndarray) -> np.ndarray:
    if colors.min() < 0.0:
        return (colors + 1.0) * 127.5
    if colors.max() <= 1.0:
        return colors * 255.0
    return colors


def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = path.read_bytes()
    marker = b"end_header\n"
    end = data.index(marker) + len(marker)
    header = data[:end].decode("ascii").splitlines()
    vertices = int(next(line for line in header if line.startswith("element vertex")).split()[-1])
    faces = int(next(line for line in header if line.startswith("element face")).split()[-1])
    vertex_dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    vertex = np.frombuffer(data, dtype=vertex_dtype, count=vertices, offset=end)
    face_dtype = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
    face = np.frombuffer(
        data, dtype=face_dtype, count=faces, offset=end + vertices * vertex_dtype.itemsize
    )
    if not np.all(face["n"] == 3):
        raise ValueError(f"{path} has faces that are not triangles")
    points = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1)
    colors = np.stack([vertex["r"], vertex["g"], vertex["b"]], axis=1)
    return points, colors, face["v"].astype(np.int32)


def rle_decode(rle: dict) -> np.ndarray:
    counts = rle["counts"]
    values = np.asarray(counts.split() if isinstance(counts, str) else counts, dtype=np.int64)
    starts, lengths = values[0::2] - 1, values[1::2]
    mask = np.zeros(int(rle["length"]), dtype=bool)
    for start, length in zip(starts, lengths, strict=True):
        mask[start : start + length] = True
    return mask


def visibility(
    points: np.ndarray,
    poses: list[np.ndarray],
    intrinsics: list[np.ndarray],
    depths: list[Path],
    image_size: tuple[int, int],
) -> np.ndarray:
    seen = np.zeros(len(points), dtype=bool)
    for pose, k, depth_path in zip(poses, intrinsics, depths, strict=True):
        depth = np.asarray(Image.open(depth_path), dtype=np.float64) / DEPTH_SCALE
        height, width = depth.shape
        sx, sy = width / image_size[0], height / image_size[1]
        w2c = np.linalg.inv(pose)
        cam = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        front = z > 1e-3
        safe = np.where(front, z, 1.0)
        u = np.round((k[0, 0] * cam[:, 0] / safe + k[0, 2]) * sx).astype(np.int64)
        v = np.round((k[1, 1] * cam[:, 1] / safe + k[1, 2]) * sy).astype(np.int64)
        inside = front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        index = np.flatnonzero(inside)
        measured = depth[v[index], u[index]]
        ok = (measured > 0) & (np.abs(z[index] - measured) <= VISIBILITY_TOLERANCE)
        seen[index[ok]] = True
    return seen


def manual_queries(path: Path | None, scene: str, kept: set[int]) -> list[EvalQuery]:
    if path is None:
        return []
    raw = json.loads(path.read_text(encoding="utf-8")).get(scene, [])
    queries = []
    for index, item in enumerate(raw):
        targets = [t for t in item["targets"] if t in kept]
        missing = sorted(set(item["targets"]) - kept)
        if missing and not targets:
            print(f"{scene}: skipped manual query {item['text']!r}: {missing} not kept")
            continue
        if missing:
            print(f"{scene}: manual query {item['text']!r} drops unkept targets {missing}")
        queries.append(
            EvalQuery.from_json(
                {
                    **item,
                    "targets": targets,
                    "query_id": f"manual:{index}:{item['text']}",
                    "manual": True,
                }
            )
        )
    return queries


def pick_scenes(root: Path, names: list[str] | None, count: int) -> list[str]:
    available = sorted(p.name for p in root.iterdir() if p.is_dir())
    if names:
        missing = sorted(set(names) - set(available))
        if missing:
            raise SystemExit(f"unknown scenes: {missing}")
        return names
    return [available[i] for i in evenly(len(available), count)]


def prepare_scene(scene: str, args: argparse.Namespace, classes: dict) -> dict:
    import torch

    frames_root = args.dataset / "Scannetpp_2D_5interval" / "val" / scene
    gt_root = args.dataset / "Scannetpp_3D" / "val"
    bundle = args.out / "bundle" / scene
    truth_dir = args.out / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(p.stem for p in (frames_root / "color").glob("*.jpg"))
    poses_all = {f: load_matrix(frames_root / "pose" / f"{f}.txt") for f in frames}
    usable = [f for f in frames if np.all(np.isfinite(poses_all[f]))]
    chosen = [usable[i] for i in evenly(len(usable), args.views)]
    poses = [poses_all[f] for f in chosen]
    intrinsics = [load_matrix(frames_root / "intrinsic" / f"{f}.txt")[:3, :3] for f in chosen]
    depths = [frames_root / "depth" / f"{f}.png" for f in chosen]
    for sub in ("images", "depth"):
        (bundle / sub).mkdir(parents=True, exist_ok=True)
    for f in chosen:
        shutil.copy2(frames_root / "color" / f"{f}.jpg", bundle / "images" / f"{f}.jpg")
    with Image.open(frames_root / "color" / f"{chosen[0]}.jpg") as image:
        image_size = list(image.size)
    cameras = {
        "frames": chosen,
        "cam_to_world": [p.tolist() for p in poses],
        "intrinsics": [k.tolist() for k in intrinsics],
        "image_size": image_size,
        "depth_scale": DEPTH_SCALE,
    }
    (bundle / "cameras.json").write_text(json.dumps(cameras))

    xyz, rgb, sem, inst = torch.load(gt_root / "groundtruth" / f"{scene}.pth", weights_only=False)
    points = np.asarray(xyz, dtype=np.float64)
    colors = to_byte_colors(np.asarray(rgb, dtype=np.float64))
    sem = np.asarray(sem, dtype=np.int64)
    inst = np.asarray(inst, dtype=np.int64)
    names = classes[classes["groundtruth_labels"]]
    stuff = classes["groundtruth_stuff_label_count"]
    unlabeled = classes["groundtruth_unlabeled_label"]
    benchmark = classes["INSTANCE_BENCHMARK84_SCANNET_PP"]

    seen = visibility(points, poses, intrinsics, depths, (image_size[0], image_size[1]))
    kept_depth = write_mesh_depth(
        bundle / "depth", chosen, poses, intrinsics, depths, image_size, points
    )
    valid = (inst >= 0) & (sem >= stuff) & (sem != unlabeled)
    mesh_points, mesh_colors, triangles = read_mesh(gt_root / "original_ply_files" / f"{scene}.ply")
    if len(mesh_points) != len(points) or np.abs(mesh_points - points).max() > 1e-4:
        raise ValueError(f"{scene}: the mesh and the ground-truth points differ")
    np.savez_compressed(
        bundle / "mesh.npz",
        vertices=mesh_points,
        colors=mesh_colors,
        triangles=triangles,
        instance=np.where(valid, inst, -1).astype(np.int32),
    )
    instance = np.full(len(points), -1, dtype=np.int32)
    objects = []
    truth_objects = []
    for object_id in np.unique(inst[valid]):
        member = valid & (inst == object_id)
        count = int(member.sum())
        labels, label_counts = np.unique(sem[member], return_counts=True)
        name = names[int(labels[np.argmax(label_counts)])]
        fraction = float(seen[member].mean())
        visible_count = int((member & seen).sum())
        kept = visible_count >= MIN_INSTANCE_POINTS and fraction >= args.min_visible
        rgb_median = np.median(colors[member], axis=0)
        low, high = points[member].min(axis=0), points[member].max(axis=0)
        record = {
            "object_id": int(object_id),
            "name": name,
            "points": count,
            "visible_points": visible_count,
            "visible_fraction": fraction,
            "kept": kept,
            "bbox_min": low.tolist(),
            "bbox_max": high.tolist(),
            "color": color_name(rgb_median),
        }
        objects.append(record)
        if kept:
            instance[member & seen] = int(object_id)
            truth_objects.append(
                TruthObject(
                    int(object_id), name, tuple(low.tolist()), tuple(high.tolist()), record["color"]
                )
            )
    ignore = (sem == unlabeled) | (sem < stuff) | (valid & (instance < 0)) | ~seen
    present = sorted(
        {names[int(s)] for s in np.unique(sem) if 0 <= s < len(names) and s != unlabeled}
    )
    queries = build_queries(
        truth_objects,
        present,
        benchmark,
        args.negatives,
        seed=int(scene, 16) % (2**32),
        cameras=poses,
    )
    queries += manual_queries(args.manual, scene, {o.object_id for o in truth_objects})
    (bundle / "queries.json").write_text(json.dumps([q.to_json() for q in queries], indent=1))
    np.savez_compressed(
        truth_dir / f"{scene}.npz",
        points=points.astype(np.float32),
        instance=instance,
        ignore=ignore,
        visible=seen,
    )
    (truth_dir / f"{scene}.json").write_text(
        json.dumps(
            {"scene": scene, "objects": objects, "present_labels": present, "cameras": cameras}
        )
    )
    (truth_dir / f"{scene}_queries.json").write_text(
        json.dumps([q.to_json() for q in queries], indent=1)
    )

    proposals = torch.load(
        gt_root / "isbnet_clsagnostic_scannetpp" / f"{scene}.pth", weights_only=False
    )
    masks = []
    for mask in proposals["ins"]:
        dense = rle_decode(mask) if isinstance(mask, dict) else np.asarray(mask).astype(bool)
        masks.append(np.flatnonzero(dense))
    conf = np.asarray([float(c) for c in proposals["conf"]], dtype=np.float32)
    offsets = np.cumsum([0] + [len(m) for m in masks]).astype(np.int64)
    flat = np.concatenate(masks) if masks else np.zeros(0, dtype=np.int64)
    np.savez_compressed(truth_dir / f"{scene}_isbnet.npz", indices=flat, offsets=offsets, conf=conf)
    return {
        "scene": scene,
        "views": len(chosen),
        "objects": len(truth_objects),
        "queries": len(queries),
        "visible_points": float(seen.mean()),
        "mesh_depth_kept": kept_depth,
    }


def write_mesh_depth(
    out: Path,
    frames: list[str],
    poses: list[np.ndarray],
    intrinsics: list[np.ndarray],
    depths: list[Path],
    image_size: list[int],
    points: np.ndarray,
) -> float:
    kept = []
    for frame, pose, k, path in zip(frames, poses, intrinsics, depths, strict=True):
        depth = np.asarray(Image.open(path), dtype=np.float64) / DEPTH_SCALE
        height, width = depth.shape
        scale = np.diag([width / image_size[0], height / image_size[1], 1.0])
        filtered = mesh_consistent_depth(depth, pose, scale @ k, points)
        kept.append(float((filtered > 0).mean()))
        raw = np.round(filtered * DEPTH_SCALE).astype(np.uint16)
        Image.fromarray(raw).save(out / f"{frame}.png")
    return float(np.mean(kept))


def main() -> None:
    args = parse_args()
    classes = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
    scenes = pick_scenes(args.dataset / "Scannetpp_2D_5interval" / "val", args.scenes, args.count)
    summaries = []
    for scene in scenes:
        summary = prepare_scene(scene, args, classes)
        summaries.append(summary)
        print(json.dumps(summary))
    manifest = {"benchmark": "scannetpp", "scenes": scenes, "views": args.views}
    (args.out / "bundle" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (args.out / "truth" / "summary.json").write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
