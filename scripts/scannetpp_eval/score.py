import json

import eval_perception
import eval_reconstruction
import eval_understanding
import numpy as np
from common import (
    CLASSES_FILE,
    load_runs,
    load_truths,
    markdown,
    parse_args,
    write_csv,
    write_report,
)

from scenetiq.evaluation.query_metrics import mean


def runtime_section(runs) -> str:
    out = ["## Runtime", ""]
    for label, results in runs.items():
        timings = [r.timing for r in results.values()]
        if not timings:
            continue
        stages = list(dict.fromkeys(s for t in timings for s in t["stages"]))
        rows = []
        for stage in stages:
            stats = [t["stages"][stage] for t in timings if stage in t["stages"]]
            seconds = mean([s["seconds"] for s in stats])
            peak = max(s["peak_gb"] for s in stats)
            rows.append([stage, f"{seconds:.1f}", f"{peak:.1f}"])
        rows.append(["total", f"{mean([t['total_seconds'] for t in timings]):.1f}", "-"])
        latencies = [s for t in timings for s in t["query_seconds"]]
        if latencies:
            rows.append(["query (mean)", f"{np.mean(latencies):.2f}", "-"])
            rows.append(["query (p95)", f"{np.percentile(latencies, 95):.2f}", "-"])
        out += [f"### {label}", "", markdown(["Stage", "Seconds", "Peak GB"], rows), ""]
    return "\n".join(out)


def main() -> None:
    args = parse_args("Score every SceneTIQ layer on ScanNet++", bundle=True, open_ended=True)
    benchmark = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))[
        "INSTANCE_BENCHMARK84_SCANNET_PP"
    ]
    truths = load_truths(args.truth)
    runs = load_runs(args, truths)
    encoder = eval_understanding.load_encoder() if args.open_ended else None
    geometry = eval_reconstruction.evaluate_runs(runs, truths, args.bundle)
    perception = eval_perception.evaluate_runs(runs, truths)
    baseline = eval_perception.baseline_for(args.truth, truths, perception)
    understanding = {
        label: eval_understanding.evaluate(label, results, truths, benchmark, encoder)
        for label, results in runs.items()
    }
    write_report(
        args.out / "report.md",
        "SceneTIQ on ScanNet++ (val)",
        [
            eval_reconstruction.section(geometry),
            eval_perception.section(perception, baseline),
            eval_understanding.section(understanding, benchmark),
            runtime_section(runs),
        ],
    )
    write_csv(args.out / "reconstruction.csv", [r for rows in geometry.values() for r in rows])
    write_csv(args.out / "perception.csv", [r for v in perception.values() for r in v["rows"]])
    write_csv(
        args.out / "understanding.csv",
        [r for v in understanding.values() for r in v["query_rows"]],
    )


if __name__ == "__main__":
    main()
