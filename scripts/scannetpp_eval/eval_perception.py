from pathlib import Path

import numpy as np
from common import (
    SEGMENTING_RUNS,
    Result,
    Truth,
    fmt,
    kept_objects,
    load_runs,
    load_truths,
    markdown,
    parse_args,
    run_kind,
    write_csv,
    write_report,
)

from scenetiq.evaluation.average_precision import ApSummary, Detection, summarize
from scenetiq.evaluation.overlap import Overlap, overlap_from_masks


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


def isbnet(directory: Path, truths: dict[str, Truth], scenes: list[str]) -> ApSummary | None:
    detections: list[Detection] = []
    overlaps: dict[str, Overlap] = {}
    targets: dict[str, list[int]] = {}
    for scene in scenes:
        overlap, conf = isbnet_overlap(directory, truths[scene])
        overlaps[scene] = overlap
        targets[scene] = kept_objects(truths[scene])
        detections += [Detection(scene, i, float(c)) for i, c in enumerate(conf)]
    return summarize(detections, targets, overlaps) if scenes else None


def best_ious(overlap: Overlap, targets: list[int]) -> np.ndarray:
    columns = overlap.gt_columns(targets)
    if not len(columns):
        return np.zeros(0)
    iou = overlap.iou()
    return iou[:, columns].max(axis=0) if len(iou) else np.zeros(len(columns))


def evaluate(label: str, results: dict[str, Result], truths: dict[str, Truth]) -> dict:
    ranked: list[Detection] = []
    flat: list[Detection] = []
    overlaps: dict[str, Overlap] = {}
    targets: dict[str, list[int]] = {}
    rows = []
    for scene, result in results.items():
        overlap = result.overlap
        overlaps[scene] = overlap
        targets[scene] = kept_objects(truths[scene])
        confidence = {inst.instance_id: inst.confidence for inst in result.instances}
        ranked += [Detection(scene, int(p), confidence.get(int(p), 1.0)) for p in overlap.pred_ids]
        flat += [Detection(scene, int(p), 1.0) for p in overlap.pred_ids]
        best = best_ious(overlap, targets[scene])
        rows.append(
            {
                "run": label,
                "scene": scene,
                "instances": len(result.instances),
                "objects": len(targets[scene]),
                "mean_best_iou": float(best.mean()) if len(best) else float("nan"),
                "found_25": float((best >= 0.25).mean()) if len(best) else float("nan"),
                "found_50": float((best >= 0.5).mean()) if len(best) else float("nan"),
            }
        )
    return {
        "rows": rows,
        "ranked": summarize(ranked, targets, overlaps) if overlaps else None,
        "flat": summarize(flat, targets, overlaps) if overlaps else None,
        "scenes": sorted(overlaps),
    }


def section(runs: dict[str, dict], baseline: ApSummary | None) -> str:
    rows = []
    if baseline is not None:
        rows.append(
            ["ISBNet (3D, GT mesh)", fmt(baseline.ap), fmt(baseline.ap50), fmt(baseline.ap25)]
            + ["-"] * 6
        )
    for label, v in runs.items():
        s, f = v["ranked"], v["flat"]
        if s is None or f is None:
            continue
        found = v["rows"]
        rows.append(
            [
                f"SceneTIQ ({label})",
                fmt(s.ap),
                fmt(s.ap50),
                fmt(s.ap25),
                fmt(f.ap50),
                f"{np.mean([r['instances'] for r in found]):.0f}",
                f"{np.nanmean([r['mean_best_iou'] for r in found]):.2f}",
                fmt(float(np.nanmean([r["found_25"] for r in found]))),
                fmt(float(np.nanmean([r["found_50"] for r in found]))),
                str(len(found)),
            ]
        )
    headers = [
        "Method",
        "AP",
        "AP50",
        "AP25",
        "AP50 (no confidence)",
        "Instances/scene",
        "Mean best IoU",
        "Objects found @25",
        "Objects found @50",
        "Scenes",
    ]
    return "\n".join(
        [
            "## Perception Layer",
            "",
            "Class-agnostic 3D Instance Segmentation. `gt-mesh` segments the ScanNet++ mesh with "
            "its poses and depth, the Open3DIS protocol; `photos` and `gt` segment the Scene "
            "and are scored after label transfer. Objects found: share of kept objects whose best "
            "Instance reaches that IoU.",
            "",
            markdown(headers, rows),
            "",
        ]
    )


def evaluate_runs(runs, truths) -> dict[str, dict]:
    return {
        label: evaluate(label, results, truths)
        for label, results in runs.items()
        if run_kind(results) in SEGMENTING_RUNS
    }


def baseline_for(directory: Path, truths, evaluated: dict[str, dict]) -> ApSummary | None:
    scenes = sorted({s for v in evaluated.values() for s in v["scenes"]})
    return isbnet(directory, truths, scenes)


def main() -> None:
    args = parse_args("Score the Perception Layer on ScanNet++")
    truths = load_truths(args.truth)
    evaluated = evaluate_runs(load_runs(args, truths), truths)
    baseline = baseline_for(args.truth, truths, evaluated)
    write_report(args.out / "perception.md", "Perception Layer", [section(evaluated, baseline)])
    write_csv(args.out / "perception.csv", [r for v in evaluated.values() for r in v["rows"]])


if __name__ == "__main__":
    main()
