import argparse
import dataclasses
import json
import shutil
import time
from pathlib import Path

import numpy as np

from scenetiq.application.grounding.query.query_answerer import QueryAnswerer, SearchableScene
from scenetiq.evaluation.replay import (
    NoParser,
    Recording,
    ReplayMissError,
    answer_json,
    viewer_from_json,
)
from scenetiq.infrastructure.storage.scene_directory import load_instances, load_viewers

COPIED = (
    "cameras.npz",
    "timings.json",
    "query_embeddings.npz",
    "replay.json",
    "views.npz",
    "masks.npz",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Answer recorded ScanNet++ Queries again on the CPU with the current code"
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*", default=None)
    return parser.parse_args()


def replay_scene(source: Path, target: Path) -> tuple[int, list[str]]:
    raw = json.loads((source / "replay.json").read_text(encoding="utf-8"))
    with np.load(source / "replay_embeddings.npz") as arrays:
        recording = Recording.from_parts(raw["recording"], dict(arrays))
    models = recording.played()
    system = QueryAnswerer(models)
    no_parser = QueryAnswerer(dataclasses.replace(models, query_parser=NoParser()))
    instances = load_instances(source / "reconstruction")
    scene = SearchableScene(instances, load_viewers(source / "reconstruction"))
    plain_scene = SearchableScene(instances)
    answers, missing = [], []
    for query in raw["queries"]:
        text, viewer = query["text"], viewer_from_json(query["viewer"])
        try:
            tick = time.monotonic()
            full = system.answer(text, scene, viewer)
            full_seconds = time.monotonic() - tick
            tick = time.monotonic()
            plain = no_parser.answer(text, plain_scene)
            plain_seconds = time.monotonic() - tick
        except ReplayMissError as exc:
            missing.append(f"{query['query_id']}: {exc}")
            continue
        answers.append(
            {
                "query_id": query["query_id"],
                "system": answer_json(full, full_seconds),
                "no_parser": answer_json(plain, plain_seconds),
            }
        )
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "reconstruction", target / "reconstruction", dirs_exist_ok=True)
    for name in COPIED:
        if (source / name).exists():
            shutil.copy2(source / name, target / name)
    (target / "answers.json").write_text(json.dumps(answers))
    (target / "replay_misses.json").write_text(json.dumps(missing, indent=1))
    return len(answers), missing


def main() -> None:
    args = parse_args()
    scenes = args.scenes or sorted(
        p.name for p in args.results.iterdir() if (p / "replay.json").exists()
    )
    if not scenes:
        raise SystemExit(f"no recorded scenes in {args.results}; rerun run_gpu.py on this code")
    for scene in scenes:
        answered, missing = replay_scene(args.results / scene, args.out / scene)
        note = f", {len(missing)} need the GPU again (see replay_misses.json)" if missing else ""
        print(f"{scene}: {answered} Queries answered{note}", flush=True)


if __name__ == "__main__":
    main()
