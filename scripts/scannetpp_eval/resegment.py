import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
from common import ICP_DISTANCE, MAX_DISTANCE, Truth, align, kept_objects, load_truth

from scenetiq.evaluation.average_precision import ApSummary, Detection, summarize
from scenetiq.evaluation.inputs import mesh_scene
from scenetiq.evaluation.overlap import Overlap, overlap_from_labels, transfer_labels
from scenetiq.perception.cloud_superpoints import GRAPH_NEIGHBORS, cloud_superpoints
from scenetiq.perception.layer import PerceptionSettings, merge, superpoints
from scenetiq.perception.mask_clustering import ClusterSettings, cluster_masks
from scenetiq.perception.mask_snapshot import unpack_masks
from scenetiq.perception.masking import ViewMasks
from scenetiq.perception.merging import MergeSettings
from scenetiq.perception.view_choice import covering_views
from scenetiq.reconstruction.fusion import VOXEL_SIZE, fuse
from scenetiq.reconstruction.point_cloud import depth_point_cloud
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.snapshot import unpack_views


@dataclasses.dataclass(frozen=True)
class Variant:
    name: str
    voxel: float = VOXEL_SIZE
    perception: PerceptionSettings = dataclasses.field(default_factory=PerceptionSettings)
    substrate: str = "tsdf"
    merger: str = "mv3dis"
    knn: int = GRAPH_NEIGHBORS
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
            "name:key=value,... with keys voxel, k_thresh, min_verts, substrate=tsdf|cloud, "
            "merger=mv3dis|maskclustering, knn, mask_views (keep only the masks of that many "
            "covering Views), the MergeSettings fields and mc_<field> for the ClusterSettings "
            "fields"
        ),
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def parse_variant(text: str) -> Variant:
    name, _, assignments = text.partition(":")
    voxel = VOXEL_SIZE
    settings = PerceptionSettings()
    merge_fields: dict[str, float | int | None] = {}
    merge_types = {f.name: str(f.type) for f in dataclasses.fields(MergeSettings)}
    cluster_types = {f.name: str(f.type) for f in dataclasses.fields(ClusterSettings)}
    cluster_fields: dict[str, float | int] = {}
    substrate = "tsdf"
    merger = "mv3dis"
    knn = GRAPH_NEIGHBORS
    mask_views = None
    for assignment in filter(None, assignments.split(",")):
        key, _, value = assignment.partition("=")
        if key == "voxel":
            voxel = float(value)
        elif key == "k_thresh":
            settings = dataclasses.replace(settings, k_thresh=float(value))
        elif key == "min_verts":
            settings = dataclasses.replace(settings, min_verts=int(value))
        elif key == "substrate":
            if value not in ("tsdf", "cloud"):
                raise SystemExit(f"unknown substrate {value!r}")
            substrate = value
        elif key == "merger":
            if value not in ("mv3dis", "maskclustering"):
                raise SystemExit(f"unknown merger {value!r}")
            merger = value
        elif key == "knn":
            knn = int(value)
        elif key == "mask_views":
            mask_views = int(value)
        elif key.startswith("mc_"):
            field = key[3:]
            if field not in cluster_types:
                raise SystemExit(f"unknown setting {key!r}")
            cluster_fields[field] = int(value) if "int" in cluster_types[field] else float(value)
        elif key not in merge_types:
            raise SystemExit(f"unknown setting {key!r}")
        elif value.lower() == "none":
            merge_fields[key] = None
        else:
            merge_fields[key] = int(value) if "int" in merge_types[key] else float(value)
    merged = dataclasses.replace(settings.merge, **merge_fields)
    return Variant(
        name,
        voxel,
        dataclasses.replace(settings, merge=merged),
        substrate,
        merger,
        knn,
        dataclasses.replace(ClusterSettings(), **cluster_fields),
        mask_views,
    )


def rebuild_scene(
    result: Path, run: str, bundle: Path | None, voxel: float, substrate: str = "tsdf"
) -> SceneGeometry:
    with np.load(result / "views.npz") as arrays:
        views = unpack_views(dict(arrays))
    if substrate == "cloud":
        return depth_point_cloud(views, voxel)
    if run == "gt-mesh":
        if bundle is None:
            raise SystemExit("gt-mesh results need --bundle for the ScanNet++ mesh")
        mesh = np.load(bundle / result.name / "mesh.npz")
        vertices, colors, triangles = mesh["vertices"], mesh["colors"], mesh["triangles"]
        return mesh_scene(vertices, colors, triangles, views, views_aligned=True)
    geometry = fuse(views, voxel)
    return SceneGeometry(geometry.vertices, geometry.colors, geometry.triangles, views, voxel, True)


def segment_scene(result: Path, truth: Truth, bundle: Path | None, variant: Variant) -> tuple:
    run = json.loads((result / "timings.json").read_text()).get("run", "da3")
    scene = rebuild_scene(result, run, bundle, variant.voxel, variant.substrate)
    _, height, width = scene.views.depth.shape
    with np.load(result / "masks.npz") as arrays:
        masks = unpack_masks(dict(arrays), height, width)
    if variant.mask_views is not None:
        chosen = set(covering_views(scene.points, scene.views, variant.mask_views))
        empty = ViewMasks(np.zeros((0, height, width), np.uint8), np.zeros(0, np.float32))
        masks = [m if i in chosen else empty for i, m in enumerate(masks)]
    if variant.merger == "maskclustering":
        instance_map = cluster_masks(scene.points, scene.views, masks, variant.cluster)
    else:
        if variant.substrate == "cloud":
            centres = np.stack([c.cam_to_world[:3, 3] for c in scene.views.cameras])
            primitives = cloud_superpoints(
                scene.points,
                centres,
                variant.perception.k_thresh,
                variant.perception.min_verts,
                variant.knn,
            )
        else:
            primitives = superpoints(scene, variant.perception)
        instance_map = merge(scene, primitives, masks, variant.perception)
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
