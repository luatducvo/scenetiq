import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
from common import ICP_DISTANCE, MAX_DISTANCE, Truth, align, kept_objects, load_truth, stored_run

from scenetiq.application.perception.mask_clustering import ClusterSettings, cluster_masks
from scenetiq.application.perception.view_selection import covering_views
from scenetiq.application.reconstruction.point_cloud_fusion import depth_point_cloud
from scenetiq.application.reconstruction.reconstruction_layer import VOXEL_SIZE
from scenetiq.domain.instance_map import ViewMasks
from scenetiq.domain.scene_geometry import SceneGeometry
from scenetiq.evaluation.average_precision import ApSummary, Detection, summarize
from scenetiq.evaluation.inputs import mesh_scene
from scenetiq.evaluation.layer_snapshots import unpack_masks, unpack_views
from scenetiq.evaluation.overlap import Overlap, overlap_from_labels, transfer_labels


@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    voxel: float = VOXEL_SIZE
    cluster: ClusterSettings = dataclasses.field(default_factory=ClusterSettings)
    mask_views: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Perception Layer again on the CPU from recorded SAM2 masks"
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=None, help="needed for gt-mesh results")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help=(
            "name:key=value,... with keys voxel, mask_views (keep only the masks of that many "
            "covering Views) and mc_<field> for the ClusterSettings fields"
        ),
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def parse_variant(text: str) -> Variant:
    name, _, assignments = text.partition(":")
    voxel = VOXEL_SIZE
    cluster_types = {f.name: str(f.type) for f in dataclasses.fields(ClusterSettings)}
    cluster_fields: dict[str, float | int] = {}
    mask_views = None
    for assignment in filter(None, assignments.split(",")):
        key, _, value = assignment.partition("=")
        if key == "voxel":
            voxel = float(value)
        elif key == "mask_views":
            mask_views = int(value)
        elif key.startswith("mc_") and key[3:] in cluster_types:
            field = key[3:]
            cluster_fields[field] = int(value) if "int" in cluster_types[field] else float(value)
        else:
            raise SystemExit(f"unknown setting {key!r}")
    return Variant(
        name, voxel, dataclasses.replace(ClusterSettings(), **cluster_fields), mask_views
    )


def rebuild_scene(result: Path, run: str, bundle: Path | None, voxel: float) -> SceneGeometry:
    with np.load(result / "views.npz") as arrays:
        views = unpack_views(dict(arrays))
    if run == "gt-mesh":
        if bundle is None:
            raise SystemExit("gt-mesh results need --bundle for the ScanNet++ mesh")
        mesh = np.load(bundle / result.name / "mesh.npz")
        vertices, colors, triangles = mesh["vertices"], mesh["colors"], mesh["triangles"]
        return mesh_scene(vertices, colors, triangles, views, views_aligned=True)
    return depth_point_cloud(views, voxel)


def segment_scene(result: Path, truth: Truth, bundle: Path | None, variant: Variant) -> tuple:
    run = stored_run(json.loads((result / "timings.json").read_text())) or "photos"
    scene = rebuild_scene(result, run, bundle, variant.voxel)
    _, height, width = scene.views.depth.shape
    with np.load(result / "masks.npz") as arrays:
        masks = unpack_masks(dict(arrays), height, width)
    if variant.mask_views is not None:
        chosen = set(covering_views(scene.points, scene.views, variant.mask_views))
        empty = ViewMasks(np.zeros((0, height, width), np.uint8), np.zeros(0, np.float32))
        masks = [m if i in chosen else empty for i, m in enumerate(masks)]
    instance_map = cluster_masks(scene.points, scene.views, masks, variant.cluster)
    ids = instance_map.instance_ids
    moved = align(result, truth, scene.points, ICP_DISTANCE)["similarity"].apply(scene.points)
    labels = transfer_labels(moved, ids, truth.points, MAX_DISTANCE)
    visible = truth.visible
    overlap = overlap_from_labels(labels[visible], truth.instance[visible], truth.ignore[visible])
    return overlap, instance_map.confidences, len(np.unique(ids[ids >= 0]))


def main() -> None:
    args = parse_args()
    scenes = args.scenes or sorted(
        p.name for p in args.results.iterdir() if (p / "masks.npz").exists()
    )
    if not scenes:
        raise SystemExit(f"no masks.npz under {args.results}; rerun run_gpu.py")
    truths = {s: load_truth(args.truth, s) for s in scenes}
    variants = [parse_variant(v) for v in (args.variant or ["base:"])]
    rows: list[tuple[str, int, ApSummary, ApSummary]] = []
    for variant in variants:
        overlaps: dict[str, Overlap] = {}
        flat: list[Detection] = []
        scored: list[Detection] = []
        targets: dict[str, list[int]] = {}
        count = 0
        tick = time.monotonic()
        for scene in scenes:
            overlap, confidence, instances = segment_scene(
                args.results / scene, truths[scene], args.bundle, variant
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
        rows.append((variant.name, count, plain, ranked))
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
