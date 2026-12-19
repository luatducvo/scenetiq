import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from importlib import import_module

import numpy as np
from common import (
    CLASSES_FILE,
    Result,
    Truth,
    column,
    fmt,
    load_runs,
    load_truths,
    markdown,
    parse_args,
    write_csv,
    write_report,
)

from scenetiq.application.grounding.query.instance_ranking import best_description, standardize
from scenetiq.domain.instance import Instance
from scenetiq.evaluation.average_precision import ApSummary, Detection, summarize
from scenetiq.evaluation.open_ended import (
    class_detections,
    closest_class,
    mean_scores,
    score_class,
)
from scenetiq.evaluation.query_metrics import evaluate_answer, mean
from scenetiq.evaluation.query_vocabulary import (
    GROUP_TITLES,
    KINDS,
    RELATION_FAMILIES,
    SCENE_GROUPS,
    QueryGroup,
    frequency_band,
)

IOUS = (0.25, 0.5)
RANKINGS = ("system", "hybrid", "image", "caption")
ANSWER_MODES = ("system", "no_parser")
OPEN_ENDED_CLASSES = 100
OPEN_ENDED_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
OE3DIS_REFERENCE = (
    "OE-3DIS (arXiv 2408.11747) on ScanNet++ val with the ground-truth mesh, AP / AP50 / AP25: "
    "Pointwise 18.4 / 29.4 / 33.6, Maskwise 16.3 / 24.8 / 29.0, Open3DIS 13.1 / 20.8 / 24.6."
)

Encoder = Callable[[list[str]], np.ndarray]


def load_encoder() -> Encoder:
    model = import_module("sentence_transformers").SentenceTransformer(OPEN_ENDED_ENCODER)
    return lambda texts: np.asarray(model.encode(texts, batch_size=256), dtype=np.float64)


def open_ended_classes(truths: dict[str, Truth]) -> list[str]:
    counts = Counter(
        o["name"].strip().lower() for t in truths.values() for o in t.meta["objects"] if o["kept"]
    )
    return [name for name, _ in counts.most_common(OPEN_ENDED_CLASSES)]


def open_ended_scores(
    results: dict[str, Result], truths: dict[str, Truth], encoder: Encoder
) -> dict:
    classes = open_ended_classes(truths)
    named = [
        (scene, inst)
        for scene, result in results.items()
        for inst in result.instances
        if inst.caption.name.strip()
    ]
    if not classes or not named:
        return {}
    vectors = encoder([inst.caption.name for _, inst in named] + classes)
    assigned = closest_class(vectors[: len(named)], vectors[len(named) :])
    detections: dict[str, list] = defaultdict(list)
    for scene in results:
        picked = [(i, inst) for i, (s, inst) in enumerate(named) if s == scene]
        grouped = class_detections(
            scene,
            [inst.instance_id for _, inst in picked],
            [classes[assigned[i]] for i, _ in picked],
            [inst.confidence for _, inst in picked],
        )
        for name, dets in grouped.items():
            detections[name] += dets
    targets: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for scene in results:
        for obj in truths[scene].meta["objects"]:
            name = obj["name"].strip().lower()
            if obj["kept"] and name in classes:
                targets[name].setdefault(scene, []).append(obj["object_id"])
    overlaps = {scene: result.overlap for scene, result in results.items()}
    per_class = {
        name: score_class(detections[name], scene_targets, overlaps)
        for name, scene_targets in targets.items()
    }
    return {"mean": mean_scores(list(per_class.values())), "classes": len(per_class)}


def ranking_scores(
    instances: list[Instance], image_query: np.ndarray, caption_query: np.ndarray
) -> dict[str, dict[int, float]]:
    ids = [inst.instance_id for inst in instances]
    image = [
        float(np.asarray(inst.image_embedding, np.float32) @ image_query)
        if inst.image_embedding is not None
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


def evaluate(
    label: str,
    results: dict[str, Result],
    truths: dict[str, Truth],
    benchmark: list[str],
    encoder: Encoder | None = None,
) -> dict:
    query_rows = []
    semantic: dict[str, dict[str, list[Detection]]] = defaultdict(lambda: defaultdict(list))
    semantic_targets: dict[str, dict[str, list[int]]] = defaultdict(dict)
    overlaps = {}
    for scene, result in results.items():
        truth = truths[scene]
        overlap = result.overlap
        overlaps[scene] = overlap
        instances = result.instances
        answers = {
            a["query_id"]: a for a in json.loads((result.directory / "answers.json").read_text())
        }
        vectors = np.load(result.directory / "query_embeddings.npz")
        vector_index = {str(q): i for i, q in enumerate(vectors["query_ids"])}
        for query in truth.queries:
            answer = answers.get(query.query_id)
            if answer is None or query.group is QueryGroup.REFERRING:
                continue
            band = frequency_band(query.class_names[0], benchmark) if query.class_names else ""
            row = {
                "run": label,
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
        "query_rows": query_rows,
        "semantic": semantic,
        "semantic_targets": semantic_targets,
        "overlaps": overlaps,
        "open_ended": open_ended_scores(results, truths, encoder) if encoder else {},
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


def section(variants: dict[str, dict], benchmark: list[str]) -> str:
    out = [
        "## Grounding Layer",
        "",
        "Language grounding and spatial reasoning. `gt-instances` describes the ScanNet++ "
        "objects themselves, so its numbers leave out every Reconstruction and Perception error; "
        "the other runs show the same Queries end to end.",
        "",
    ]
    for label, v in variants.items():
        q = v["query_rows"]
        found = [r for r in q if r["targets"] > 0]
        out += [f"### Overview ({label})", ""]
        rows = [
            grounding_row(GROUP_TITLES[group], [r for r in found if r["group"] == group.value])
            for group in SCENE_GROUPS
        ]
        rows.append(grounding_row("All", found))
        out += [markdown(GROUNDING_HEADERS, [r for r in rows if r]), ""]

        for group in SCENE_GROUPS:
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

        if scores := v.get("open_ended"):
            mean_row = scores["mean"]
            headers = ["AP", "AP50", "AP25", "AR", "RC50", "RC25", "Classes"]
            row = [
                fmt(x)
                for x in (
                    mean_row.ap,
                    mean_row.ap50,
                    mean_row.ap25,
                    mean_row.ar,
                    mean_row.rc50,
                    mean_row.rc25,
                )
            ] + [str(scores["classes"])]
            out += [
                f"### Open-ended naming (OE-3DIS protocol) ({label})",
                "",
                f"Instance names from Captioning are matched to the {OPEN_ENDED_CLASSES} most "
                f"common kept ScanNet++ classes by cosine similarity of {OPEN_ENDED_ENCODER} "
                "embeddings, then scored per class and averaged over the classes present.",
                "",
                markdown(headers, [row]),
                "",
                OE3DIS_REFERENCE,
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
            for group in SCENE_GROUPS
            if (part := [r for r in found if r["group"] == group.value])
        ]
        headers = ["Group", "F1@25 parser", "F1@25 no parser", "Acc@25 parser", "Acc@25 no parser"]
        out += [markdown(headers, rows), ""]
    return "\n".join(out)


def main() -> None:
    args = parse_args("Score the Grounding Layer on ScanNet++", open_ended=True)
    benchmark = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))[
        "INSTANCE_BENCHMARK84_SCANNET_PP"
    ]
    truths = load_truths(args.truth)
    encoder = load_encoder() if args.open_ended else None
    evaluated = {
        label: evaluate(label, results, truths, benchmark, encoder)
        for label, results in load_runs(args, truths).items()
    }
    write_report(args.out / "grounding.md", "Grounding Layer", [section(evaluated, benchmark)])
    write_csv(args.out / "grounding.csv", [r for v in evaluated.values() for r in v["query_rows"]])


if __name__ == "__main__":
    main()
