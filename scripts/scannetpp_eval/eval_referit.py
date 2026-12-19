import json
import math
from collections import defaultdict

import numpy as np
from common import (
    Result,
    Truth,
    load_runs,
    load_truths,
    markdown,
    parse_args,
    write_csv,
    write_report,
)

from scenetiq.evaluation.query_vocabulary import QueryGroup
from scenetiq.evaluation.referit import (
    NR3D_SPLITS,
    SCANREFER_IOUS,
    SCANREFER_SPLITS,
    accuracy_by_split,
    box_from_points,
    box_hits,
    box_iou,
)

ANSWER_MODES = ("system", "no_parser")
NR3D_RUNS = ("gt-instances",)
RUN_NOTES = {
    "gt-instances": "GT mesh and GT objects as proposals",
    "gt-mesh": "GT mesh, SAM2 proposals",
    "gt": "point cloud of the GT depth, SAM2 proposals",
    "photos": "photos only, SceneTIQ proposals",
}
SCANREFER_REFERENCE = [
    ["ZSVG3D (CVPR 2024)", "Mask3D proposals", "36.4", "32.7"],
    ["SeeGround (CVPR 2025)", "Mask3D proposals", "44.1", "39.4"],
    ["SeeGround (CVPR 2025)", "GT proposals", "59.5", "-"],
    ["View-on-Graph", "Mask3D proposals", "44.8", "40.3"],
    ["Z3D", "MaskClustering proposals", "54.2", "46.0"],
    ["DUSt3R to Z3D", "images only", "31.2", "12.9"],
    ["VLM-Grounder (CoRL 2024)", "images only, 250 samples", "51.6", "32.8"],
]
NR3D_REFERENCE = [
    ["ZSVG3D (CVPR 2024)", "39.0", "46.5", "31.7", "36.8", "40.0"],
    ["SeeGround (CVPR 2025)", "46.1", "54.5", "38.3", "42.3", "48.2"],
    ["View-on-Graph", "47.6", "58.9", "37.2", "39.4", "52.1"],
    ["QVR3D (Qwen3-VL-8B)", "53.6", "60.1", "47.7", "49.1", "56.1"],
]
REFERENCE_NOTE = (
    "Reference rows are the zero-shot numbers published by each method's authors (ScanRefer "
    "Acc@0.25 / Acc@0.5 over the 9508 val descriptions unless noted; Nr3D with ground-truth "
    "objects); they are not rerun here."
)


def referring(truth: Truth) -> list:
    return [q for q in truth.queries if q.group is QueryGroup.REFERRING]


def instance_box(result: Result, instance_id: int):
    return box_from_points(result.moved[result.instance_ids == instance_id])


def top1(block: dict) -> int | None:
    matches = block["matches"]
    return int(matches[0]["instance_id"]) if matches else None


def evaluate(label: str, results: dict[str, Result], truths: dict[str, Truth]) -> dict:
    rows = []
    for scene, result in results.items():
        truth = truths[scene]
        queries = referring(truth)
        if not queries:
            continue
        answers = {
            a["query_id"]: a for a in json.loads((result.directory / "answers.json").read_text())
        }
        objects = {o["object_id"]: o for o in truth.meta["objects"]}
        present = {int(i) for i in np.unique(result.instance_ids) if i >= 0}
        for query in queries:
            answer = answers.get(query.query_id)
            if answer is None:
                continue
            target = query.targets[0]
            low = np.asarray(objects[target]["bbox_min"], dtype=np.float64)
            high = np.asarray(objects[target]["bbox_max"], dtype=np.float64)
            for mode in ANSWER_MODES:
                predicted = top1(answer[mode])
                row = {
                    "run": label,
                    "scene": scene,
                    "query_id": query.query_id,
                    "benchmark": query.kind,
                    "tags": " ".join(query.tags),
                    "mode": mode,
                    "target": target,
                    "predicted": -1 if predicted is None else predicted,
                    "target_present": float(target in present),
                    "iou": math.nan,
                    "exact": math.nan,
                }
                if query.kind == "scanrefer":
                    box = None if predicted is None else instance_box(result, predicted)
                    row["iou"] = 0.0 if box is None else box_iou(box, (low, high))
                else:
                    row["exact"] = float(predicted == target)
                rows.append(row)
    return {"rows": rows, "kind": next(iter({r.run for r in results.values()}), "")}


def percent(value: float) -> str:
    return "-" if math.isnan(value) else f"{100 * value:.1f}"


def scanrefer_rows(label: str, kind: str, rows: list[dict], mode: str) -> list[str] | None:
    part = [r for r in rows if r["benchmark"] == "scanrefer" and r["mode"] == mode]
    if not part:
        return None
    tags = [r["tags"].split() for r in part]
    cells = {}
    for iou in SCANREFER_IOUS:
        hits = box_hits([r["iou"] for r in part], iou)
        for name, score in accuracy_by_split(hits, tags, SCANREFER_SPLITS).items():
            cells[name, iou] = score
    counts = {name: cells[name, SCANREFER_IOUS[0]].count for name in SCANREFER_SPLITS}
    name = f"SceneTIQ {label} (ours{'' if mode == 'system' else ', no parser'})"
    out = [name, RUN_NOTES.get(kind, kind), str(counts["Overall"])]
    for split in ("Overall", "Unique", "Multiple"):
        out += [percent(cells[split, i].value) for i in SCANREFER_IOUS]
    return out


def nr3d_rows(label: str, rows: list[dict], mode: str) -> list[str] | None:
    part = [r for r in rows if r["benchmark"] == "nr3d" and r["mode"] == mode]
    if not part:
        return None
    scores = accuracy_by_split(
        [bool(r["exact"]) for r in part], [r["tags"].split() for r in part], NR3D_SPLITS
    )
    name = f"SceneTIQ {label} (ours{'' if mode == 'system' else ', no parser'})"
    return [
        name,
        str(scores["Overall"].count),
        *[percent(scores[s].value) for s in NR3D_SPLITS],
    ]


def present_rate(rows: list[dict], benchmark: str) -> float:
    part = [
        r["target_present"] for r in rows if r["benchmark"] == benchmark and r["mode"] == "system"
    ]
    return float(np.mean(part)) if part else math.nan


def section(variants: dict[str, dict]) -> str:
    out = ["## Grounding benchmarks (ScanRefer, Nr3D)", ""]
    scan, nr3d, coverage = [], [], []
    for label, variant in variants.items():
        rows = variant["rows"]
        for mode in ANSWER_MODES:
            if row := scanrefer_rows(label, variant["kind"], rows, mode):
                scan.append(row)
            if variant["kind"] in NR3D_RUNS and (row := nr3d_rows(label, rows, mode)):
                nr3d.append(row)
        coverage.append(
            [
                label,
                percent(present_rate(rows, "scanrefer")),
                percent(present_rate(rows, "nr3d")),
            ]
        )
    if scan:
        headers = ["Method", "Input", "n"]
        for split in SCANREFER_SPLITS:
            headers += [f"{split} @0.25", f"{split} @0.5"]
        reference = [[n, i, "-", a, b, "-", "-", "-", "-"] for n, i, a, b in SCANREFER_REFERENCE]
        out += [
            "### ScanRefer (Acc@IoU, %, axis-aligned boxes, top-1 Instance)",
            "",
            markdown(headers, scan + reference),
            "",
        ]
    if nr3d:
        headers = ["Method", "n", *NR3D_SPLITS]
        reference = [[n, "-", *rest] for n, *rest in NR3D_REFERENCE]
        out += [
            "### Nr3D (accuracy, %, ground-truth objects, top-1 Instance)",
            "",
            markdown(headers, nr3d + reference),
            "",
        ]
    if scan or nr3d:
        out += [REFERENCE_NOTE, ""]
        headers = ["Run", "ScanRefer targets kept as an Instance", "Nr3D targets kept"]
        out += [
            "Share of descriptions whose target object is an Instance of the run "
            "(an unseen object is dropped by Grounding and counts as wrong):",
            "",
            markdown(headers, coverage),
            "",
        ]
    return "\n".join(out)


def has_referring(truths: dict[str, Truth]) -> bool:
    return any(referring(t) for t in truths.values())


def main() -> None:
    args = parse_args("Score ScanRefer and Nr3D")
    truths = load_truths(args.truth)
    evaluated = {
        label: evaluate(label, results, truths)
        for label, results in load_runs(args, truths).items()
    }
    write_report(args.out / "referit.md", "Grounding benchmarks", [section(evaluated)])
    by_run = defaultdict(list)
    for label, variant in evaluated.items():
        by_run[label] += variant["rows"]
    write_csv(args.out / "referit.csv", [r for rows in by_run.values() for r in rows])


if __name__ == "__main__":
    main()
