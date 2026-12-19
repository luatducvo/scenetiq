import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scenetiq.domain.instance import Instance
from scenetiq.evaluation.alignment import refine_icp, trajectory_error, umeyama
from scenetiq.evaluation.eval_query import EvalQuery
from scenetiq.evaluation.geometry import subsample
from scenetiq.evaluation.overlap import Overlap, overlap_from_labels, transfer_labels
from scenetiq.infrastructure.storage.ply_codec import decode_ply
from scenetiq.infrastructure.storage.scene_directory import (
    INSTANCE_IDS_FILE,
    POINTS_FILE,
    load_instances,
)

REPO = Path(__file__).resolve().parents[2]
CLASSES_FILE = REPO / "datasets" / "scannetpp" / "open3dis_classes.json"
MAX_DISTANCE = 0.05
ICP_DISTANCE = 0.1
GEOMETRY_RUNS = ("photos", "gt")
SEGMENTING_RUNS = ("photos", "gt", "gt-mesh")
RENAMED_RUNS = {"da3": "photos"}


@dataclass
class Truth:
    scene: str
    points: np.ndarray
    instance: np.ndarray
    ignore: np.ndarray
    visible: np.ndarray
    meta: dict
    queries: list[EvalQuery]


@dataclass
class Result:
    scene: str
    run: str
    directory: Path
    points: np.ndarray
    moved: np.ndarray
    instance_ids: np.ndarray
    instances: list[Instance]
    overlap: Overlap
    ate: float
    scale: float
    timing: dict


def parse_args(
    description: str, bundle: bool = False, open_ended: bool = False
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument(
        "--results", nargs="+", required=True, help="one or more label=directory pairs"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-distance", type=float, default=MAX_DISTANCE)
    parser.add_argument("--icp-distance", type=float, default=ICP_DISTANCE)
    if bundle:
        parser.add_argument("--bundle", type=Path, default=None)
    if open_ended:
        parser.add_argument(
            "--no-open-ended",
            dest="open_ended",
            action="store_false",
            help="skip the OE-3DIS table, which needs sentence-transformers",
        )
    return parser.parse_args()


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


def load_truths(directory: Path) -> dict[str, Truth]:
    scenes = sorted(p.stem for p in directory.glob("*.npz") if not p.stem.endswith("_isbnet"))
    return {scene: load_truth(directory, scene) for scene in scenes}


def kept_objects(truth: Truth) -> list[int]:
    return [o["object_id"] for o in truth.meta["objects"] if o["kept"]]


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


def load_result(
    directory: Path, truth: Truth, max_distance: float, icp_distance: float
) -> Result | None:
    if not (directory / "timings.json").exists():
        return None
    timing = json.loads((directory / "timings.json").read_text())
    stored = directory / "reconstruction"
    points, _ = decode_ply((stored / POINTS_FILE).read_bytes())
    instance_ids = np.frombuffer((stored / INSTANCE_IDS_FILE).read_bytes(), dtype="<i4")
    aligned = align(directory, truth, points, icp_distance)
    moved = aligned["similarity"].apply(points)
    labels = transfer_labels(moved, instance_ids, truth.points, max_distance)
    visible = truth.visible
    return Result(
        scene=truth.scene,
        run=stored_run(timing),
        directory=directory,
        points=points,
        moved=moved,
        instance_ids=instance_ids,
        instances=load_instances(stored),
        overlap=overlap_from_labels(
            labels[visible], truth.instance[visible], truth.ignore[visible]
        ),
        ate=aligned["ate"],
        scale=aligned["scale"],
        timing=timing,
    )


def load_runs(args: argparse.Namespace, truths: dict[str, Truth]) -> dict[str, dict[str, Result]]:
    runs: dict[str, dict[str, Result]] = {}
    for pair in args.results:
        label, _, directory = pair.partition("=")
        loaded = {}
        for scene, truth in truths.items():
            result = load_result(
                Path(directory) / scene, truth, args.max_distance, args.icp_distance
            )
            if result is None:
                print(f"{label}/{scene}: no result, skipped")
            else:
                loaded[scene] = result
        runs[label] = loaded
    return runs


def stored_run(timing: dict) -> str:
    run = timing.get("run", timing.get("geometry", ""))
    return RENAMED_RUNS.get(run, run)


def run_kind(results: dict[str, Result]) -> str:
    kinds = {r.run for r in results.values()}
    return kinds.pop() if len(kinds) == 1 else ""


def fmt(value: float | None, percent: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{100 * value:.1f}" if percent else f"{value:.3f}"


def markdown(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def column(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, title: str, sections: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([f"# {title}", "", *sections]), encoding="utf-8")
    print(f"report written to {path}")
