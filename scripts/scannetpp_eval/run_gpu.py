import argparse
import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from scenetiq.api.dependencies import Models
from scenetiq.domain.query import ParsedQuery, QueryParseError
from scenetiq.domain.scene import Camera, Capture, Stage, View
from scenetiq.pipeline.view_data import ViewData
from scenetiq.query.answer import Answer, answer_query
from scenetiq.storage.artifacts import save_reconstruction

GT_WIDTH = 640
GT_HEIGHT = 480


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SceneTIQ on prepared ScanNet++ scenes")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry", choices=("da3", "gt"), default="da3")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


class TimingReporter:
    def __init__(self) -> None:
        self.stages: dict[str, dict[str, float]] = {}
        self.notes: list[str] = []
        self._stage: str | None = None
        self._started = 0.0

    def _close(self) -> None:
        import torch

        if self._stage is not None:
            self.stages[self._stage] = {
                "seconds": time.monotonic() - self._started,
                "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            }
            self._stage = None

    def stage(self, stage: Stage) -> None:
        import torch

        self._close()
        torch.cuda.reset_peak_memory_stats()
        self._stage, self._started = stage.value, time.monotonic()
        print(f"  stage {stage.value}", flush=True)

    def finish(self) -> None:
        self._close()

    def checkpoint(self) -> None:
        return None

    def progress(self, total: int) -> Callable[[], None]:
        return lambda: None

    def note(self, message: str) -> None:
        self.notes.append(message)
        print(f"  note: {message}", flush=True)


class GroundTruthReconstructor:
    def __init__(self, cameras: dict, depth_dir: Path) -> None:
        self.cameras = cameras
        self.depth_dir = depth_dir

    def reconstruct(self, views: list[View]) -> ViewData:
        width, height = self.cameras["image_size"]
        sx, sy = GT_WIDTH / width, GT_HEIGHT / height
        scale = np.diag([sx, sy, 1.0])
        images, depths, cameras = [], [], []
        for view, frame, pose, k in zip(
            views,
            self.cameras["frames"],
            self.cameras["cam_to_world"],
            self.cameras["intrinsics"],
            strict=True,
        ):
            with Image.open(view.path) as image:
                images.append(np.asarray(image.convert("RGB").resize((GT_WIDTH, GT_HEIGHT))))
            with Image.open(self.depth_dir / f"{frame}.png") as depth:
                resized = depth.resize((GT_WIDTH, GT_HEIGHT), Image.Resampling.NEAREST)
                depths.append(np.asarray(resized, dtype=np.float32) / self.cameras["depth_scale"])
            cameras.append(
                Camera(
                    cam_to_world=np.asarray(pose, dtype=np.float32),
                    intrinsics=(scale @ np.asarray(k)).astype(np.float32),
                    width=GT_WIDTH,
                    height=GT_HEIGHT,
                )
            )
        return ViewData(
            images=np.stack(images).astype(np.uint8),
            depth=np.stack(depths).astype(np.float32),
            cameras=cameras,
        )


class NoParser:
    def parse(self, text: str) -> ParsedQuery:
        raise QueryParseError("parser disabled for the ablation")


def answer_json(answer: Answer, seconds: float) -> dict:
    return {
        "matches": [
            {
                "instance_id": m.instance_id,
                "score": m.score,
                "image_score": m.image_score,
                "caption_score": m.caption_score,
                "anchors": [a.instance_id for a in m.anchors],
            }
            for m in answer.matches
        ],
        "relations_applied": answer.relations_applied,
        "relations_stated": answer.relations_stated,
        "unsupported": list(answer.unsupported),
        "parse_failed": answer.parse_failed,
        "seconds": seconds,
    }


def run_scene(scene: str, args: argparse.Namespace, models: Models) -> None:
    from scenetiq.pipeline.model_pipeline import ModelPipeline

    source = args.bundle / scene
    target = args.out / scene
    cameras = json.loads((source / "cameras.json").read_text())
    views = [View(source / "images" / f"{f}.jpg") for f in cameras["frames"]]
    pipeline = models.pipeline
    if args.geometry == "gt":
        assert isinstance(pipeline, ModelPipeline)
        pipeline = ModelPipeline(
            GroundTruthReconstructor(cameras, source / "depth"),
            pipeline.masker,
            pipeline.up_estimator,
            pipeline.image_encoder,
            pipeline.captioner,
            pipeline.caption_encoder,
        )
    reporter = TimingReporter()
    started = time.monotonic()
    reconstruction = pipeline.run(Capture(views), reporter)
    reporter.finish()
    total = time.monotonic() - started
    save_reconstruction(target / "reconstruction", reconstruction)
    np.savez(
        target / "cameras.npz",
        cam_to_world=np.stack([c.cam_to_world for c in reconstruction.cameras]),
        intrinsics=np.stack([c.intrinsics for c in reconstruction.cameras]),
        frames=np.asarray(cameras["frames"]),
    )

    queries = json.loads((source / "queries.json").read_text())
    instances = reconstruction.instances
    answers = []
    image_vectors, caption_vectors = [], []
    query_seconds = []
    for query in queries:
        text = query["text"]
        tick = time.monotonic()
        full = answer_query(
            text, instances, models.text_encoder, models.caption_encoder, models.query_parser
        )
        full_seconds = time.monotonic() - tick
        query_seconds.append(full_seconds)
        tick = time.monotonic()
        plain = answer_query(
            text, instances, models.text_encoder, models.caption_encoder, NoParser()
        )
        plain_seconds = time.monotonic() - tick
        image_vectors.append(models.text_encoder.encode(text))
        caption_vectors.append(models.caption_encoder.encode_query(text))
        answers.append(
            {
                "query_id": query["query_id"],
                "system": answer_json(full, full_seconds),
                "no_parser": answer_json(plain, plain_seconds),
            }
        )
    (target / "answers.json").write_text(json.dumps(answers))
    np.savez(
        target / "query_embeddings.npz",
        query_ids=np.asarray([q["query_id"] for q in queries]),
        image=np.stack(image_vectors) if image_vectors else np.zeros((0, 0)),
        caption=np.stack(caption_vectors) if caption_vectors else np.zeros((0, 0)),
    )
    timings = {
        "geometry": args.geometry,
        "views": len(views),
        "points": len(reconstruction.points),
        "instances": len(instances),
        "total_seconds": total,
        "stages": reporter.stages,
        "notes": reporter.notes,
        "query_seconds": query_seconds,
    }
    (target / "timings.json").write_text(json.dumps(timings, indent=1))


def main() -> None:
    from scenetiq.main import build_models

    args = parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    scenes = args.scenes or manifest["scenes"]
    models = build_models()
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        done = args.out / scene / "timings.json"
        if done.exists() and not args.force:
            print(f"{scene}: done already", flush=True)
            continue
        (args.out / scene).mkdir(parents=True, exist_ok=True)
        print(f"{scene}: running ({args.geometry})", flush=True)
        try:
            run_scene(scene, args, models)
            print(f"{scene}: ok", flush=True)
        except Exception:
            (args.out / scene / "error.txt").write_text(traceback.format_exc())
            print(f"{scene}: failed, see error.txt", flush=True)


if __name__ == "__main__":
    main()
