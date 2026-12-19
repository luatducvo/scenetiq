import argparse
import csv
import json
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

import numpy as np
import prepare
from PIL import Image

from scenetiq.evaluation import sens
from scenetiq.evaluation.eval_query import EvalQuery
from scenetiq.evaluation.query_vocabulary import QueryGroup, color_name
from scenetiq.evaluation.referit import (
    multiplicity,
    nr3d_tags,
    parse_stimulus,
    parse_tokens,
    scanrefer_class,
)
from scenetiq.evaluation.scannet import (
    apply_transform,
    parse_axis_alignment,
    parse_label_map,
    parse_ply,
    vertex_instances,
)

NR3D_COLUMNS = ("stimulus_id", "scan_id", "utterance", "tokens")
SCANREFER_FIELDS = ("scene_id", "object_id", "ann_id", "description")
LABEL_MAP = "scannetv2-labels.combined.tsv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ScanNet scenes for ScanRefer and Nr3D")
    parser.add_argument("--scannet", type=Path, required=True)
    parser.add_argument("--scanrefer", type=Path, default=None)
    parser.add_argument("--nr3d", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, default=None)
    parser.add_argument("--allow-any-scene", action="store_true")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-per-scene", type=int, default=None)
    parser.add_argument("--views", type=int, default=80)
    parser.add_argument("--min-visible", type=float, default=0.3)
    return parser.parse_args()


def load_scanrefer(path: Path) -> list[dict]:
    records = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        missing = [f for f in SCANREFER_FIELDS if f not in item]
        if missing:
            raise SystemExit(f"{path}: an entry has no {missing}")
        records.append(
            {
                "scene": item["scene_id"],
                "target": int(item["object_id"]),
                "key": f"scanrefer:{item['scene_id']}:{item['object_id']}:{item['ann_id']}",
                "text": item["description"],
            }
        )
    return records


def load_nr3d(path: Path) -> list[dict]:
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in NR3D_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing}, found {reader.fieldnames}")
        for row_index, row in enumerate(reader):
            stimulus = parse_stimulus(row["stimulus_id"])
            if stimulus.n_objects < 2:
                continue
            tags = nr3d_tags(stimulus.n_objects, parse_tokens(row["tokens"]))
            records.append(
                {
                    "scene": row["scan_id"],
                    "target": stimulus.target_id,
                    "key": f"nr3d:{row['scan_id']}:{row_index}",
                    "text": row["utterance"],
                    "tags": tags,
                }
            )
    return records


def sample(records: list[dict], limit: int | None) -> list[dict]:
    ordered = sorted(records, key=lambda r: r["key"])
    if limit is None:
        return ordered
    return [ordered[i] for i in prepare.evenly(len(ordered), limit)]


def pick_scenes(wanted: list[str] | None, with_data: set[str], limit: int | None) -> list[str]:
    available = sorted(with_data)
    if wanted:
        missing = sorted(set(wanted) - with_data)
        if missing:
            raise SystemExit(f"no scans or referring data for {missing}")
        return list(wanted)
    if limit is None:
        return available
    return [available[i] for i in prepare.evenly(len(available), limit)]


class SensSource:
    def __init__(self, path: Path, stack: ExitStack, scratch: Path) -> None:
        self.stream: BinaryIO = stack.enter_context(path.open("rb"))
        self.header = sens.read_header(self.stream)
        self.frames = sens.index_frames(self.stream, self.header)
        self.scratch = scratch
        self.image_size = (self.header.color_width, self.header.color_height)
        self.intrinsic = self.header.color_intrinsics[:3, :3]

    def names(self) -> list[str]:
        return [f"{f.index:06d}" for f in self.frames]

    def pose(self, name: str) -> np.ndarray:
        return self.frames[int(name)].cam_to_world

    def copy_color(self, name: str, target: Path) -> None:
        frame = self.frames[int(name)]
        target.write_bytes(sens.read_color(self.stream, self.header, frame))

    def depth_path(self, name: str) -> Path:
        frame = self.frames[int(name)]
        depth = sens.read_depth(self.stream, self.header, frame)
        raw = np.round(depth * prepare.DEPTH_SCALE).astype(np.uint16)
        path = self.scratch / f"{name}.png"
        Image.fromarray(raw).save(path)
        return path


class ExtractedSource:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.intrinsic = prepare.load_matrix(root / "intrinsic" / "intrinsic_color.txt")[:3, :3]
        names = self.names()
        with Image.open(root / "color" / f"{names[0]}.jpg") as image:
            self.image_size = image.size

    def names(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "color").glob("*.jpg"))

    def pose(self, name: str) -> np.ndarray:
        return prepare.load_matrix(self.root / "pose" / f"{name}.txt")

    def copy_color(self, name: str, target: Path) -> None:
        shutil.copy2(self.root / "color" / f"{name}.jpg", target)

    def depth_path(self, name: str) -> Path:
        return self.root / "depth" / f"{name}.png"


def frame_source(scannet: Path, scene: str, stack: ExitStack, scratch: Path):
    for root in (scannet / "extracted" / scene, scannet / scene, scannet / "scans" / scene):
        if (root / "color").is_dir() and (root / "pose").is_dir() and (root / "depth").is_dir():
            return ExtractedSource(root)
    path = scannet / "scans" / scene / f"{scene}.sens"
    if not path.exists():
        raise SystemExit(f"{scene}: neither {path} nor an extracted color/pose/depth folder")
    return SensSource(path, stack, scratch)


def prepare_scene(
    scene: str,
    queries: list[dict],
    args: argparse.Namespace,
    label_map: dict[str, int],
) -> dict:
    scans = args.scannet / "scans" / scene
    bundle = args.out / "bundle" / scene
    truth_dir = args.out / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "depth"):
        (bundle / sub).mkdir(parents=True, exist_ok=True)

    alignment = parse_axis_alignment((scans / f"{scene}.txt").read_text())
    vertices, colors, triangles = parse_ply((scans / f"{scene}_vh_clean_2.ply").read_bytes())
    points = apply_transform(vertices, alignment)
    segments = json.loads((scans / f"{scene}_vh_clean_2.0.010000.segs.json").read_text())
    aggregation = json.loads((scans / f"{scene}.aggregation.json").read_text())
    inst, labels = vertex_instances(segments["segIndices"], aggregation["segGroups"])
    if len(inst) != len(points):
        raise ValueError(f"{scene}: {len(inst)} segment indices for {len(points)} vertices")
    classes = {oid: scanrefer_class(label_map.get(name, 0)) for oid, name in labels.items()}

    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=args.out) as scratch:
        source = frame_source(args.scannet, scene, stack, Path(scratch))
        names = source.names()
        poses_all = {n: alignment @ source.pose(n) for n in names}
        usable = [n for n in names if np.all(np.isfinite(poses_all[n]))]
        chosen = [usable[i] for i in prepare.evenly(len(usable), args.views)]
        poses = [poses_all[n] for n in chosen]
        intrinsics = [source.intrinsic for _ in chosen]
        image_size = list(source.image_size)
        depths = [source.depth_path(n) for n in chosen]
        for n in chosen:
            source.copy_color(n, bundle / "images" / f"{n}.jpg")
        seen = prepare.visibility(points, poses, intrinsics, depths, (image_size[0], image_size[1]))
        for n, path in zip(chosen, depths, strict=True):
            shutil.copy2(path, bundle / "depth" / f"{n}.png")
    cameras = {
        "frames": chosen,
        "cam_to_world": [p.tolist() for p in poses],
        "intrinsics": [k.tolist() for k in intrinsics],
        "image_size": image_size,
        "depth_scale": prepare.DEPTH_SCALE,
    }
    (bundle / "cameras.json").write_text(json.dumps(cameras))

    valid = inst >= 0
    np.savez_compressed(
        bundle / "mesh.npz",
        vertices=points,
        colors=colors,
        triangles=triangles,
        instance=inst.astype(np.int32),
    )
    instance = np.full(len(points), -1, dtype=np.int32)
    objects = []
    for object_id in np.unique(inst[valid]):
        member = inst == object_id
        count = int(member.sum())
        fraction = float(seen[member].mean())
        visible_count = int((member & seen).sum())
        kept = visible_count >= prepare.MIN_INSTANCE_POINTS and fraction >= args.min_visible
        low, high = points[member].min(axis=0), points[member].max(axis=0)
        record = {
            "object_id": int(object_id),
            "name": labels[int(object_id)],
            "class18": classes[int(object_id)],
            "points": count,
            "visible_points": visible_count,
            "visible_fraction": fraction,
            "kept": kept,
            "bbox_min": low.tolist(),
            "bbox_max": high.tolist(),
            "color": color_name(np.median(colors[member], axis=0)),
        }
        objects.append(record)
        if kept:
            instance[member & seen] = int(object_id)
    ignore = ~valid | (valid & (instance < 0)) | ~seen

    eval_queries = []
    dropped = 0
    for item in queries:
        if item["target"] not in classes:
            dropped += 1
            continue
        kind = item["key"].split(":")[0]
        tags = item.get("tags") or (multiplicity(classes, item["target"]),)
        eval_queries.append(
            EvalQuery(
                query_id=item["key"],
                text=item["text"],
                group=QueryGroup.REFERRING,
                kind=kind,
                targets=(item["target"],),
                class_names=(labels[item["target"]],),
                tags=tuple(tags),
            )
        )
    payload = json.dumps([q.to_json() for q in eval_queries], indent=1)
    (bundle / "queries.json").write_text(payload)
    (truth_dir / f"{scene}_queries.json").write_text(payload)
    np.savez_compressed(
        truth_dir / f"{scene}.npz",
        points=points.astype(np.float32),
        instance=instance,
        ignore=ignore,
        visible=seen,
    )
    present = sorted(set(labels.values()))
    (truth_dir / f"{scene}.json").write_text(
        json.dumps(
            {"scene": scene, "objects": objects, "present_labels": present, "cameras": cameras}
        )
    )
    return {
        "scene": scene,
        "views": len(chosen),
        "objects": len(objects),
        "queries": len(eval_queries),
        "dropped_queries": dropped,
        "visible_points": float(seen.mean()),
    }


def main() -> None:
    args = parse_args()
    if args.scanrefer is None and args.nr3d is None:
        raise SystemExit("give --scanrefer, --nr3d or both")
    if args.nr3d is not None and args.val_list is None and not args.allow_any_scene:
        raise SystemExit("Nr3D tests on the ScanNet val scenes: give --val-list scannetv2_val.txt")
    val = None
    if args.val_list is not None:
        val = {line.strip() for line in args.val_list.read_text().splitlines() if line.strip()}
    label_map = parse_label_map((args.scannet / LABEL_MAP).read_text(encoding="utf-8"))
    by_scene: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    sources = (("scanrefer", args.scanrefer, load_scanrefer), ("nr3d", args.nr3d, load_nr3d))
    for name, path, loader in sources:
        if path is None:
            continue
        for record in loader(path):
            if val is None or record["scene"] in val:
                by_scene[record["scene"]][name].append(record)
    scanned = {p.name for p in (args.scannet / "scans").iterdir() if p.is_dir()}
    scenes = pick_scenes(args.scenes, set(by_scene) & scanned, args.max_scenes)
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for scene in scenes:
        queries = [
            q for found in by_scene[scene].values() for q in sample(found, args.max_per_scene)
        ]
        summary = prepare_scene(scene, queries, args, label_map)
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    benchmark = (
        "scannet" if args.scanrefer and args.nr3d else "scanrefer" if args.scanrefer else "nr3d"
    )
    manifest = {"benchmark": benchmark, "scenes": scenes, "views": args.views}
    (args.out / "bundle" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (args.out / "truth" / "summary.json").write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
