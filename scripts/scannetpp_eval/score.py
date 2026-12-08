import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scenetiq.domain.scene import Instance
from scenetiq.evaluation.alignment import Similarity, refine_icp, trajectory_error, umeyama
from scenetiq.evaluation.average_precision import ApSummary, Detection, summarize
from scenetiq.evaluation.geometry import subsample, surface_scores
from scenetiq.evaluation.overlap import (
    Overlap,
    overlap_from_labels,
    overlap_from_masks,
    transfer_labels,
)
from scenetiq.evaluation.query_metrics import evaluate_answer, mean
from scenetiq.evaluation.query_set import (
    GROUP_TITLES,
    KINDS,
    RELATION_FAMILIES,
    EvalQuery,
    QueryGroup,
    frequency_band,
)
from scenetiq.query.ranking import best_description, standardize
from scenetiq.storage.artifacts import (
    INSTANCE_IDS_FILE,
    POINTS_FILE,
    decode_ply,
    load_instances,
)

REPO = Path(__file__).resolve().parents[2]
CLASSES_FILE = REPO / "datasets" / "scannetpp" / "open3dis_classes.json"
IOUS = (0.25, 0.5)
RANKINGS = ("system", "hybrid", "image", "caption")
ANSWER_MODES = ("system", "no_parser")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score SceneTIQ results on ScanNet++")
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument(
        "--results", nargs="+", required=True, help="one or more label=directory pairs"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-distance", type=float, default=0.05)
    parser.add_argument("--icp-distance", type=float, default=0.1)
    parser.add_argument("--surface-threshold", type=float, default=0.05)
    return parser.parse_args()


@dataclass
class Truth:
    scene: str
    points: np.ndarray
    instance: np.ndarray
    ignore: np.ndarray
    visible: np.ndarray
    meta: dict
    queries: list[EvalQuery]


def load_truth(directory: Path, scene: str) -> Truth:
    arrays = np.load(directory / f"{scene}.npz")
    queries = json.loads((directory / f"{scene}_queries.json").read_text())
    return Truth(
        scene=scene,
        points=arrays["points"].astype(np.float64),
        instance=arrays["instance"],
        ignore=arrays["ignore"],
        visible=arrays["visible"],
        meta=json.loads((directory / f"{scene}.json").read_text()),
        queries=[EvalQuery.from_json(q) for q in queries],
    )


def kept_objects(truth: Truth) -> list[int]:
    return [o["object_id"] for o in truth.meta["objects"] if o["kept"]]


def isbnet_overlap(directory: Path, truth: Truth) -> tuple[Overlap, np.ndarray]:
    data = np.load(directory / f"{truth.scene}_isbnet.npz")
    offsets = data["offsets"]
    compact = np.cumsum(truth.visible) - 1
    masks = []
    for i in range(len(offsets) - 1):
        mask = data["indices"][offsets[i] : offsets[i + 1]]
        masks.append(compact[mask[truth.visible[mask]]])
    visible = truth.visible
    return overlap_from_masks(masks, truth.instance[visible], truth.ignore[visible]), data["conf"]


def align(result: Path, truth: Truth, points: np.ndarray, icp_distance: float) -> dict:
    cameras = np.load(result / "cameras.npz")
    predicted = cameras["cam_to_world"][:, :3, 3].astype(np.float64)
    reference = np.asarray(truth.meta["cameras"]["cam_to_world"], dtype=np.float64)[:, :3, 3]
    initial = umeyama(predicted, reference)
    ate = trajectory_error(initial.apply(predicted), reference)
    refined = refine_icp(
        subsample(points, 100_000),
        subsample(truth.points[truth.visible], 300_000),
        initial,
        icp_distance,
    )
    return {"similarity": refined, "ate": ate, "scale": initial.scale}


def ranking_scores(
    instances: list[Instance], image_query: np.ndarray, caption_query: np.ndarray
) -> dict[str, dict[int, float]]:
    ids = [inst.instance_id for inst in instances]
    image = [
        float(np.asarray(inst.embedding, np.float32) @ image_query)
        if inst.embedding is not None
        else 0.0
        for inst in instances
    ]
    caption = [best_description(inst.caption_embeddings, caption_query)[0] for inst in instances]
    image_z, caption_z = standardize(image), standardize(caption)
    return {
        "image": dict(zip(ids, image_z, strict=True)),
        "caption": dict(zip(ids, caption_z, strict=True)),
        "hybrid": {i: (a + b) / 2 for i, a, b in zip(ids, image_z, caption_z, strict=True)},
    }


def score_variant(label: str, results: Path, truths: dict[str, Truth], args: argparse.Namespace):
    scene_rows = []
    query_rows = []
    agnostic: list[Detection] = []
    agnostic_targets: dict[str, list[int]] = {}
    overlaps: dict[str, Overlap] = {}
    semantic: dict[str, dict[str, list[Detection]]] = defaultdict(lambda: defaultdict(list))
    semantic_targets: dict[str, dict[str, list[int]]] = defaultdict(dict)
    timings = []
    for scene, truth in truths.items():
        result = results / scene
        if not (result / "timings.json").exists():
            print(f"{label}/{scene}: no result, skipped")
            continue
        directory = result / "reconstruction"
        points, _ = decode_ply((directory / POINTS_FILE).read_bytes())
        instance_ids = np.frombuffer((directory / INSTANCE_IDS_FILE).read_bytes(), dtype="<i4")
        instances = load_instances(directory)
        aligned = align(result, truth, points, args.icp_distance)
        similarity: Similarity = aligned["similarity"]
        moved = similarity.apply(points)
        labels = transfer_labels(moved, instance_ids, truth.points, args.max_distance)
        visible = truth.visible
        overlap = overlap_from_labels(
            labels[visible], truth.instance[visible], truth.ignore[visible]
        )
        overlaps[scene] = overlap
        agnostic_targets[scene] = kept_objects(truth)
        agnostic += [Detection(scene, int(p), 1.0) for p in overlap.pred_ids]
        surface = surface_scores(
            subsample(moved, 300_000),
            subsample(truth.points[truth.visible], 300_000),
            args.surface_threshold,
        )
        timing = json.loads((result / "timings.json").read_text())
        timings.append(timing)
        scene_rows.append(
            {
                "variant": label,
                "scene": scene,
                "views": timing["views"],
                "instances": len(instances),
                "ate_m": aligned["ate"],
                "scale": aligned["scale"],
                "accuracy_m": surface.accuracy,
                "completeness_m": surface.completeness,
                "chamfer_m": surface.chamfer,
                "precision_5cm": surface.precision,
                "recall_5cm": surface.recall,
                "fscore_5cm": surface.fscore,
                "total_seconds": timing["total_seconds"],
            }
        )

        answers = {a["query_id"]: a for a in json.loads((result / "answers.json").read_text())}
        vectors = np.load(result / "query_embeddings.npz")
        vector_index = {str(q): i for i, q in enumerate(vectors["query_ids"])}
        for query in truth.queries:
            answer = answers.get(query.query_id)
            if answer is None:
                continue
            band = frequency_band(query.class_names[0], args.benchmark) if query.class_names else ""
            row = {
                "variant": label,
                "scene": scene,
                "query_id": query.query_id,
                "text": query.text,
                "group": query.group.value,
                "kind": query.kind,
                "family": query.family,
                "manual": query.manual,
                "multiplicity": query.multiplicity,
                "band": band,
                "targets": len(query.targets),
            }
            for mode in ANSWER_MODES:
                block = answer[mode]
                returned = [m["instance_id"] for m in block["matches"]]
                row[f"{mode}_returned"] = len(returned)
                row[f"{mode}_relations_applied"] = block["relations_applied"]
                row[f"{mode}_parse_failed"] = block["parse_failed"]
                row[f"{mode}_unsupported"] = bool(block["unsupported"])
                row[f"{mode}_seconds"] = block["seconds"]
                for iou in IOUS:
                    outcome = evaluate_answer(returned, query.targets, overlap, iou)
                    tag = f"{mode}@{int(iou * 100)}"
                    row[f"{tag}_precision"] = outcome.precision
                    row[f"{tag}_recall"] = outcome.recall
                    row[f"{tag}_f1"] = outcome.f1
                    row[f"{tag}_top1"] = (
                        math.nan if outcome.top1_hit is None else float(outcome.top1_hit)
                    )
                    row[f"{tag}_rejected"] = float(outcome.rejected)
            query_rows.append(row)
            if query.group is QueryGroup.SEMANTIC and query.kind == "name":
                name = query.class_names[0]
                semantic_targets[name][scene] = list(query.targets)
                semantic[name]["system"] += [
                    Detection(scene, m["instance_id"], m["score"])
                    for m in answer["system"]["matches"]
                ]
                index = vector_index.get(query.query_id)
                if index is not None and instances:
                    scores = ranking_scores(
                        instances, vectors["image"][index], vectors["caption"][index]
                    )
                    for ranking, by_id in scores.items():
                        semantic[name][ranking] += [
                            Detection(scene, iid, s) for iid, s in by_id.items()
                        ]
    return {
        "scene_rows": scene_rows,
        "query_rows": query_rows,
        "agnostic": summarize(agnostic, agnostic_targets, overlaps) if overlaps else None,
        "semantic": semantic,
        "semantic_targets": semantic_targets,
        "overlaps": overlaps,
        "timings": timings,
    }


def semantic_table(variant: dict, benchmark: list[str]) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for ranking in RANKINGS:
        per_class: dict[str, ApSummary] = {}
        for name, targets in variant["semantic_targets"].items():
            dets = variant["semantic"][name][ranking]
            per_class[name] = summarize(dets, targets, variant["overlaps"])
        row = {
            "mAP": mean([s.ap for s in per_class.values()]),
            "mAP50": mean([s.ap50 for s in per_class.values()]),
            "mAP25": mean([s.ap25 for s in per_class.values()]),
        }
        for band in ("head", "common", "tail"):
            row[f"{band} mAP25"] = mean(
                [s.ap25 for n, s in per_class.items() if frequency_band(n, benchmark) == band]
            )
        row["classes"] = float(len(per_class))
        table[ranking] = row
    return table


def fmt(value: float, percent: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{100 * value:.1f}" if percent else f"{value:.3f}"


def markdown(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def rows_where(rows: list[dict], **filters) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def column(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


GROUNDING_HEADERS = ["Subset", "Queries", "P@25", "R@25", "F1@25", "F1@50", "Acc@25", "Acc@50"]


def grounding_row(name: str, rows: list[dict]) -> list[str] | None:
    if not rows:
        return None
    return [
        name,
        str(len(rows)),
        fmt(mean(column(rows, "system@25_precision"))),
        fmt(mean(column(rows, "system@25_recall"))),
        fmt(mean(column(rows, "system@25_f1"))),
        fmt(mean(column(rows, "system@50_f1"))),
        fmt(mean(column(rows, "system@25_top1"))),
        fmt(mean(column(rows, "system@50_top1"))),
    ]


def report(variants: dict[str, dict], isbnet: ApSummary | None, benchmark: list[str]) -> str:
    out = ["# SceneTIQ on ScanNet++ (val)", ""]
    out += ["## 1. Instance segmentation, class-agnostic", ""]
    rows = []
    if isbnet is not None:
        rows.append(["ISBNet (3D, GT mesh)", fmt(isbnet.ap), fmt(isbnet.ap50), fmt(isbnet.ap25)])
    for label, v in variants.items():
        s = v["agnostic"]
        if s is not None:
            rows.append([f"SceneTIQ ({label})", fmt(s.ap), fmt(s.ap50), fmt(s.ap25)])
    out += [markdown(["Method", "AP", "AP50", "AP25"], rows), ""]

    out += ["## 2. Grounding queries", ""]
    for label, v in variants.items():
        q = v["query_rows"]
        found = [r for r in q if r["targets"] > 0]
        out += [f"### 2.0 Overview ({label})", ""]
        rows = [
            grounding_row(GROUP_TITLES[group], [r for r in found if r["group"] == group.value])
            for group in QueryGroup
        ]
        rows.append(grounding_row("All", found))
        out += [markdown(GROUNDING_HEADERS, [r for r in rows if r]), ""]

        for group in QueryGroup:
            subset = [r for r in found if r["group"] == group.value]
            out += [f"### {GROUP_TITLES[group]} ({label})", ""]
            rows = [
                grounding_row(kind, [r for r in subset if r["kind"] == kind])
                for kind in KINDS[group]
            ]
            out += [markdown(GROUNDING_HEADERS, [r for r in rows if r]), ""]
            if group is QueryGroup.SPATIAL:
                rows = [
                    grounding_row(family, [r for r in subset if r["family"] == family])
                    for family in dict.fromkeys(RELATION_FAMILIES.values())
                ]
                out += [
                    "By relation family:",
                    "",
                    markdown(GROUNDING_HEADERS, [r for r in rows if r]),
                    "",
                ]
            if group in (QueryGroup.SPATIAL, QueryGroup.COMPOSITIONAL):
                rows = [
                    [
                        kind,
                        str(len(part)),
                        fmt(mean([float(r["system_relations_applied"]) for r in part])),
                        fmt(mean([float(r["system_unsupported"]) for r in part])),
                        fmt(mean([float(r["system_parse_failed"]) for r in part])),
                    ]
                    for kind in KINDS[group]
                    if (part := [r for r in subset if r["kind"] == kind])
                ]
                headers = ["Kind", "Queries", "Relations applied", "Unsupported", "Parse failed"]
                out += ["How the parser read them:", "", markdown(headers, rows), ""]
            if group is QueryGroup.SEMANTIC:
                rows = [
                    grounding_row(f"{key}={value}", [r for r in subset if r[key] == value])
                    for key, values in (
                        ("multiplicity", ("unique", "multiple")),
                        ("band", ("head", "common", "tail", "other")),
                    )
                    for value in values
                ]
                out += [
                    "By multiplicity and class frequency:",
                    "",
                    markdown(GROUNDING_HEADERS, [r for r in rows if r]),
                    "",
                ]
                table = semantic_table(v, benchmark)
                rows = [
                    [
                        ranking,
                        str(int(row["classes"])),
                        fmt(row["mAP"]),
                        fmt(row["mAP50"]),
                        fmt(row["mAP25"]),
                        fmt(row["head mAP25"]),
                        fmt(row["common mAP25"]),
                        fmt(row["tail mAP25"]),
                    ]
                    for ranking, row in table.items()
                ]
                headers = ["Ranking", "Classes", "mAP", "mAP50", "mAP25", "head", "common", "tail"]
                out += [
                    "Open-vocabulary segmentation on the 84 benchmark classes (semantic AP):",
                    "",
                    markdown(headers, rows),
                    "",
                ]
                absent = [r for r in q if r["group"] == group.value and r["kind"] == "absent"]
                rows = [
                    [
                        mode,
                        str(len(absent)),
                        fmt(mean(column(absent, f"{mode}@25_rejected"))),
                        fmt(mean(column(absent, f"{mode}_returned")), percent=False),
                    ]
                    for mode in ANSWER_MODES
                    if absent
                ]
                out += [
                    "Absent objects (rejection):",
                    "",
                    markdown(["Mode", "Queries", "Rejected", "Mean returned"], rows),
                    "",
                ]

        out += [f"### Parser ablation ({label})", ""]
        rows = [
            [
                GROUP_TITLES[group],
                fmt(mean(column(part, "system@25_f1"))),
                fmt(mean(column(part, "no_parser@25_f1"))),
                fmt(mean(column(part, "system@25_top1"))),
                fmt(mean(column(part, "no_parser@25_top1"))),
            ]
            for group in QueryGroup
            if (part := [r for r in found if r["group"] == group.value])
        ]
        headers = ["Group", "F1@25 parser", "F1@25 no parser", "Acc@25 parser", "Acc@25 no parser"]
        out += [markdown(headers, rows), ""]

    out += ["## 3. Reconstruction", ""]
    rows = []
    for label, v in variants.items():
        s = v["scene_rows"]
        if s:
            rows.append(
                [
                    label,
                    str(len(s)),
                    f"{100 * mean(column(s, 'ate_m')):.1f}",
                    f"{mean(column(s, 'scale')):.3f}",
                    f"{100 * mean(column(s, 'accuracy_m')):.1f}",
                    f"{100 * mean(column(s, 'completeness_m')):.1f}",
                    f"{100 * mean(column(s, 'chamfer_m')):.1f}",
                    fmt(mean(column(s, "fscore_5cm"))),
                ]
            )
    headers = ["Geometry", "Scenes", "ATE cm", "Scale", "Acc cm", "Comp cm", "Chamfer cm", "F@5cm"]
    out += [markdown(headers, rows), ""]

    out += ["## 4. Runtime", ""]
    for label, v in variants.items():
        timings = v["timings"]
        if not timings:
            continue
        stages = list(dict.fromkeys(s for t in timings for s in t["stages"]))
        rows = []
        for stage in stages:
            runs = [t["stages"][stage] for t in timings if stage in t["stages"]]
            seconds = mean([r["seconds"] for r in runs])
            peak = max(r["peak_gb"] for r in runs)
            rows.append([stage, f"{seconds:.1f}", f"{peak:.1f}"])
        rows.append(["total", f"{mean([t['total_seconds'] for t in timings]):.1f}", "-"])
        latencies = [s for t in timings for s in t["query_seconds"]]
        if latencies:
            rows.append(["query (mean)", f"{np.mean(latencies):.2f}", "-"])
            rows.append(["query (p95)", f"{np.percentile(latencies, 95):.2f}", "-"])
        out += [f"### {label}", "", markdown(["Stage", "Seconds", "Peak GB"], rows), ""]
    return "\n".join(out)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    classes = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
    args.benchmark = classes["INSTANCE_BENCHMARK84_SCANNET_PP"]
    scenes = sorted(p.stem for p in args.truth.glob("*.npz") if not p.stem.endswith("_isbnet"))
    truths = {scene: load_truth(args.truth, scene) for scene in scenes}
    variants = {}
    for pair in args.results:
        label, _, directory = pair.partition("=")
        variants[label] = score_variant(label, Path(directory), truths, args)
    used = sorted({s for v in variants.values() for s in v["overlaps"]})
    isbnet_dets: list[Detection] = []
    isbnet_overlaps: dict[str, Overlap] = {}
    targets: dict[str, list[int]] = {}
    for scene in used:
        overlap, conf = isbnet_overlap(args.truth, truths[scene])
        isbnet_overlaps[scene] = overlap
        targets[scene] = kept_objects(truths[scene])
        isbnet_dets += [Detection(scene, i, float(c)) for i, c in enumerate(conf)]
    isbnet = summarize(isbnet_dets, targets, isbnet_overlaps) if used else None
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(report(variants, isbnet, args.benchmark), encoding="utf-8")
    write_csv(args.out / "per_scene.csv", [r for v in variants.values() for r in v["scene_rows"]])
    write_csv(args.out / "per_query.csv", [r for v in variants.values() for r in v["query_rows"]])
    print(f"report written to {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
