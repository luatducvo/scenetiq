import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
from score import align, kept_objects, load_truth

from scenetiq.evaluation.average_precision import ApSummary, Detection, summarize
from scenetiq.evaluation.overlap import Overlap, overlap_from_labels, transfer_labels
from scenetiq.pipeline.snapshot import unpack_segmentation
from scenetiq.pipeline.stages.confidence import instance_confidence
from scenetiq.pipeline.stages.fusion import VOXEL_SIZE, fuse
from scenetiq.pipeline.stages.merging import MergeSettings, merge_instances
from scenetiq.pipeline.stages.superpoints import K_THRESH, MIN_VERTS, mesh_superpoints

MAX_DISTANCE = 0.05
ICP_DISTANCE = 0.1


@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    voxel: float = VOXEL_SIZE
    k_thresh: float = K_THRESH
    min_verts: int = MIN_VERTS
    merge: MergeSettings = dataclasses.field(default_factory=MergeSettings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge recorded SAM2 masks again on the CPU and score class-agnostic AP"
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="name:key=value,... with keys voxel, k_thresh, min_verts and the MergeSettings fields",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def parse_variant(text: str) -> Variant:
    name, _, assignments = text.partition(":")
    voxel, k_thresh, min_verts = VOXEL_SIZE, K_THRESH, MIN_VERTS
    merge: dict[str, float | int | None] = {}
    merge_types = {f.name: str(f.type) for f in dataclasses.fields(MergeSettings)}
    for assignment in filter(None, assignments.split(",")):
        key, _, value = assignment.partition("=")
        if key == "voxel":
            voxel = float(value)
        elif key == "k_thresh":
            k_thresh = float(value)
        elif key == "min_verts":
            min_verts = int(value)
        elif key not in merge_types:
            raise SystemExit(f"unknown setting {key!r}")
        elif value.lower() == "none":
            merge[key] = None
        else:
            merge[key] = int(value) if "int" in merge_types[key] else float(value)
    settings = dataclasses.replace(MergeSettings(), **merge)
    return Variant(name, voxel, k_thresh, min_verts, settings)


def segment_scene(result: Path, truth, variant: Variant) -> tuple:
    with np.load(result / "segmentation.npz") as arrays:
        view_data, masks = unpack_segmentation(dict(arrays))
    geometry = fuse(view_data, variant.voxel)
    points = geometry.vertices
    primitives = mesh_superpoints(points, geometry.triangles, variant.k_thresh, variant.min_verts)
    ids = merge_instances(points, primitives, view_data, masks, variant.merge)
    confidence = instance_confidence(points, ids, view_data, masks)
    moved = align(result, truth, points, ICP_DISTANCE)["similarity"].apply(points)
    labels = transfer_labels(moved, ids, truth.points, MAX_DISTANCE)
    visible = truth.visible
    overlap = overlap_from_labels(labels[visible], truth.instance[visible], truth.ignore[visible])
    return overlap, confidence, len(np.unique(ids[ids >= 0]))


def main() -> None:
    args = parse_args()
    scenes = args.scenes or sorted(
        p.name for p in args.results.iterdir() if (p / "segmentation.npz").exists()
    )
    if not scenes:
        raise SystemExit(f"no segmentation.npz under {args.results}; rerun run_gpu.py")
    truths = {s: load_truth(args.truth, s) for s in scenes}
    variants = [parse_variant(v) for v in (args.variant or ["base:"])]
    rows: list[tuple[str, int, ApSummary, ApSummary]] = []
    for variant in variants:
        name = variant.name
        overlaps: dict[str, Overlap] = {}
        flat: list[Detection] = []
        scored: list[Detection] = []
        targets: dict[str, list[int]] = {}
        count = 0
        tick = time.monotonic()
        for scene in scenes:
            overlap, confidence, instances = segment_scene(
                args.results / scene, truths[scene], variant
            )
            overlaps[scene] = overlap
            targets[scene] = kept_objects(truths[scene])
            flat += [Detection(scene, int(p), 1.0) for p in overlap.pred_ids]
            scored += [
                Detection(scene, int(p), confidence.get(int(p), 0.0)) for p in overlap.pred_ids
            ]
            count += instances
        plain, ranked = summarize(flat, targets, overlaps), summarize(scored, targets, overlaps)
        print(
            json.dumps(
                {
                    **dataclasses.asdict(variant),
                    "instances": count,
                    "seconds": round(time.monotonic() - tick, 1),
                    "plain": dataclasses.asdict(plain),
                    "confidence": dataclasses.asdict(ranked),
                }
            ),
            flush=True,
        )
        rows.append((name, count, plain, ranked))
    lines = [
        "| Variant | Instances | AP | AP50 | AP25 | AP (conf) | AP50 (conf) | AP25 (conf) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, count, plain, ranked in rows:
        values = [plain.ap, plain.ap50, plain.ap25, ranked.ap, ranked.ap50, ranked.ap25]
        cells = " | ".join(f"{100 * v:.1f}" for v in values)
        lines.append(f"| {name} | {count} | {cells} |")
    table = "\n".join(lines)
    print(table)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table + "\n")


if __name__ == "__main__":
    main()
