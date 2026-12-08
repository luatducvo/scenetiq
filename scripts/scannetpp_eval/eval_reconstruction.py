import json
from pathlib import Path

import numpy as np
from common import (
    GEOMETRY_RUNS,
    Result,
    Truth,
    column,
    fmt,
    load_runs,
    load_truths,
    markdown,
    parse_args,
    run_kind,
    write_csv,
    write_report,
)
from PIL import Image

from scenetiq.evaluation.depth import depth_errors
from scenetiq.evaluation.geometry import subsample, surface_scores
from scenetiq.evaluation.query_metrics import mean

SURFACE_THRESHOLD = 0.05


def scene_depth(result: Result, bundle: Path) -> tuple[float, float]:
    views = np.load(result.directory / "views.npz")
    cameras = json.loads((bundle / result.scene / "cameras.json").read_text())
    rel, d1, weights = [], [], []
    for frame, predicted in zip(cameras["frames"], views["depth"], strict=True):
        height, width = predicted.shape
        with Image.open(bundle / result.scene / "depth" / f"{frame}.png") as image:
            resized = image.resize((width, height), Image.Resampling.NEAREST)
            truth = np.asarray(resized, dtype=np.float64) / cameras["depth_scale"]
        abs_rel, delta1, count = depth_errors(predicted, truth, result.scale)
        if count:
            rel.append(abs_rel)
            d1.append(delta1)
            weights.append(count)
    if not weights:
        return float("nan"), float("nan")
    return float(np.average(rel, weights=weights)), float(np.average(d1, weights=weights))


def evaluate(
    label: str, results: dict[str, Result], truths: dict[str, Truth], bundle: Path | None
) -> list[dict]:
    rows = []
    for scene, result in results.items():
        truth = truths[scene]
        surface = surface_scores(
            subsample(result.moved, 300_000),
            subsample(truth.points[truth.visible], 300_000),
            SURFACE_THRESHOLD,
        )
        has_views = bundle is not None and (result.directory / "views.npz").exists()
        abs_rel, delta1 = scene_depth(result, bundle) if has_views else (np.nan, np.nan)
        rows.append(
            {
                "run": label,
                "scene": scene,
                "views": result.timing["views"],
                "ate_m": result.ate,
                "scale": result.scale,
                "depth_abs_rel": abs_rel,
                "depth_delta1": delta1,
                "accuracy_m": surface.accuracy,
                "completeness_m": surface.completeness,
                "chamfer_m": surface.chamfer,
                "precision_5cm": surface.precision,
                "recall_5cm": surface.recall,
                "fscore_5cm": surface.fscore,
            }
        )
    return rows


def section(runs: dict[str, list[dict]]) -> str:
    headers = [
        "Run",
        "Scenes",
        "ATE cm",
        "Scale",
        "AbsRel",
        "δ<1.25",
        "Acc cm",
        "Comp cm",
        "Chamfer cm",
        "F@5cm",
    ]
    rows = [
        [
            label,
            str(len(s)),
            f"{100 * mean(column(s, 'ate_m')):.1f}",
            f"{mean(column(s, 'scale')):.3f}",
            fmt(mean(column(s, "depth_abs_rel"))),
            fmt(mean(column(s, "depth_delta1"))),
            f"{100 * mean(column(s, 'accuracy_m')):.1f}",
            f"{100 * mean(column(s, 'completeness_m')):.1f}",
            f"{100 * mean(column(s, 'chamfer_m')):.1f}",
            fmt(mean(column(s, "fscore_5cm"))),
        ]
        for label, s in runs.items()
        if s
    ]
    return "\n".join(
        [
            "## Reconstruction Layer",
            "",
            "Photos to geometry, against the ScanNet++ mesh, poses and depth "
            "(Sim(3) on camera centres, then ICP; AbsRel and δ in % after that scale).",
            "",
            markdown(headers, rows),
            "",
        ]
    )


def evaluate_runs(runs, truths, bundle: Path | None) -> dict[str, list[dict]]:
    return {
        label: evaluate(label, results, truths, bundle)
        for label, results in runs.items()
        if run_kind(results) in GEOMETRY_RUNS
    }


def main() -> None:
    args = parse_args("Score the Reconstruction Layer on ScanNet++", bundle=True)
    truths = load_truths(args.truth)
    evaluated = evaluate_runs(load_runs(args, truths), truths, args.bundle)
    write_report(args.out / "reconstruction.md", "Reconstruction Layer", [section(evaluated)])
    write_csv(args.out / "reconstruction.csv", [r for rows in evaluated.values() for r in rows])


if __name__ == "__main__":
    main()
