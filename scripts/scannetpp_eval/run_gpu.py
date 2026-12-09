import argparse
import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from scenetiq.api.dependencies import Models
from scenetiq.domain.query import Viewer, camera_viewer
from scenetiq.domain.scene import Camera, Reconstruction, Stage, View
from scenetiq.evaluation.alignment import Similarity, umeyama
from scenetiq.evaluation.query_set import EvalQuery
from scenetiq.evaluation.replay import (
    NoParser,
    Recording,
    answer_json,
    scene_viewer,
    viewer_to_json,
)
from scenetiq.evaluation.truth_layers import TruthPerception, TruthReconstruction
from scenetiq.grounding.query.answer import answer_query
from scenetiq.grounding.query.parser import VLMQueryParser
from scenetiq.perception.layer import (
    MaskClusteringPerception,
    PerceptionMethod,
    PerceptionSettings,
    SuperpointPerception,
)
from scenetiq.perception.mask_snapshot import pack_masks
from scenetiq.pipeline import ModelPipeline
from scenetiq.reconstruction.layer import (
    CloudReconstruction,
    DepthReconstruction,
    FusedReconstruction,
    ReconstructionMethod,
)
from scenetiq.reconstruction.snapshot import pack_views
from scenetiq.reconstruction.view_data import ViewData
from scenetiq.storage.artifacts import save_reconstruction

GT_WIDTH = 640
GT_HEIGHT = 480
PARSE_CACHE_SIZE = 100_000
RUNS = ("da3", "da3-cloud", "gt", "gt-mesh", "gt-instances")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SceneTIQ on prepared ScanNet++ scenes")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=["da3"])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--mask-views", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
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


class RecordingMasker:
    def __init__(self, masker) -> None:
        self.masker = masker
        self.masks: list = []

    def masks_for(self, view_data: ViewData, image_paths, checkpoint):
        self.masks = self.masker.masks_for(view_data, image_paths, checkpoint)
        return self.masks


def build_methods(
    run: str,
    source: Path,
    cameras: dict,
    pipeline: ModelPipeline,
    recorder: RecordingMasker,
    mask_views: int | None = None,
) -> tuple[ReconstructionMethod, PerceptionMethod]:
    base = pipeline.reconstruction
    assert isinstance(base, DepthReconstruction)
    perception = SuperpointPerception(recorder, PerceptionSettings(mask_views=mask_views))
    if run == "da3":
        return FusedReconstruction(base.reconstructor, base.up_estimator), perception
    if run == "da3-cloud":
        return (
            CloudReconstruction(base.reconstructor, base.up_estimator),
            MaskClusteringPerception(recorder, mask_views=mask_views),
        )
    truth_views = GroundTruthReconstructor(cameras, source / "depth")
    if run == "gt":
        return FusedReconstruction(truth_views, base.up_estimator), perception
    mesh = np.load(source / "mesh.npz")
    reconstruction = TruthReconstruction(
        truth_views, mesh["vertices"], mesh["colors"], mesh["triangles"]
    )
    if run == "gt-mesh":
        return reconstruction, perception
    return reconstruction, TruthPerception(mesh["instance"])


def scene_to_truth(cameras: list[Camera], truth_poses: list) -> Similarity:
    estimated = np.stack([c.cam_to_world[:3, 3] for c in cameras]).astype(np.float64)
    reference = np.stack([np.asarray(p, dtype=np.float64)[:3, 3] for p in truth_poses])
    return umeyama(estimated, reference)


def query_viewer(query: EvalQuery, to_truth: Similarity) -> Viewer | None:
    return None if query.viewer is None else scene_viewer(query.viewer, to_truth)


def run_scene(scene: str, run: str, args: argparse.Namespace, models: Models) -> None:
    source = args.bundle / scene
    target = args.out / run / scene
    cameras = json.loads((source / "cameras.json").read_text())
    views = [View(source / "images" / f"{f}.jpg") for f in cameras["frames"]]
    image_paths = [view.path for view in views]
    pipeline = models.pipeline
    assert isinstance(pipeline, ModelPipeline)
    assert isinstance(pipeline.perception, SuperpointPerception | MaskClusteringPerception)
    recorder = RecordingMasker(pipeline.perception.masker)
    reconstruction_method, perception_method = build_methods(
        run, source, cameras, pipeline, recorder, args.mask_views
    )
    reporter = TimingReporter()
    started = time.monotonic()
    with pipeline.resident_parked():
        geometry = reconstruction_method.run(views, reporter)
        instance_map = perception_method.run(geometry, image_paths, reporter)
    grounded = pipeline.grounding.run(geometry, instance_map, image_paths, reporter)
    reporter.finish()
    total = time.monotonic() - started
    reconstruction = Reconstruction(
        points=geometry.points,
        colors=geometry.colors,
        instance_ids=grounded.instance_ids,
        cameras=geometry.views.cameras,
        instances=grounded.instances,
        crops=grounded.crops,
    )
    save_reconstruction(target / "reconstruction", reconstruction)
    np.savez_compressed(target / "views.npz", **pack_views(geometry.views))
    if recorder.masks:
        _, height, width = geometry.views.depth.shape
        np.savez_compressed(target / "masks.npz", **pack_masks(recorder.masks, height, width))
    np.savez(
        target / "cameras.npz",
        cam_to_world=np.stack([c.cam_to_world for c in reconstruction.cameras]),
        intrinsics=np.stack([c.intrinsics for c in reconstruction.cameras]),
        frames=np.asarray(cameras["frames"]),
    )

    queries = [EvalQuery.from_json(q) for q in json.loads((source / "queries.json").read_text())]
    if run != "gt-instances":
        queries = [q for q in queries if q.kind != "nr3d"]
    tick = time.monotonic()
    if isinstance(models.query_parser, VLMQueryParser):
        models.query_parser.parse_many([q.text for q in queries])
    parse_seconds = time.monotonic() - tick
    to_truth = scene_to_truth(reconstruction.cameras, cameras["cam_to_world"])
    recording = Recording()
    text_encoder, caption_encoder, parser, matcher = recording.recorders(
        models.text_encoder, models.caption_encoder, models.query_parser, models.label_matcher
    )
    instances = reconstruction.instances
    viewers = [camera_viewer(c.cam_to_world) for c in reconstruction.cameras]
    reranker = None if args.no_rerank else models.reranker
    reranked_count = 0
    answers = []
    replayed = []
    image_vectors, caption_vectors = [], []
    query_seconds = []
    for query in queries:
        text = query.text
        viewer = query_viewer(query, to_truth)
        replayed.append(
            {"query_id": query.query_id, "text": text, "viewer": viewer_to_json(viewer)}
        )
        tick = time.monotonic()
        full = answer_query(
            text,
            instances,
            text_encoder,
            caption_encoder,
            parser,
            matcher,
            viewer,
            viewers,
            reranker,
            reconstruction.crops.get,
        )
        full_seconds = time.monotonic() - tick
        query_seconds.append(full_seconds)
        reranked_count += full.reranked
        tick = time.monotonic()
        plain = answer_query(text, instances, text_encoder, caption_encoder, NoParser(), matcher)
        plain_seconds = time.monotonic() - tick
        image_vectors.append(models.text_encoder.encode(text))
        caption_vectors.append(models.caption_encoder.encode_query(text))
        answers.append(
            {
                "query_id": query.query_id,
                "system": answer_json(full, full_seconds),
                "no_parser": answer_json(plain, plain_seconds),
            }
        )
    (target / "answers.json").write_text(json.dumps(answers))
    (target / "replay.json").write_text(
        json.dumps({"recording": recording.to_json(), "queries": replayed}, ensure_ascii=False)
    )
    np.savez(target / "replay_embeddings.npz", **recording.arrays())
    np.savez(
        target / "query_embeddings.npz",
        query_ids=np.asarray([q.query_id for q in queries]),
        image=np.stack(image_vectors) if image_vectors else np.zeros((0, 0)),
        caption=np.stack(caption_vectors) if caption_vectors else np.zeros((0, 0)),
    )
    import torch

    timings = {
        "gpu": torch.cuda.get_device_name(),
        "run": run,
        "point_spacing": geometry.point_spacing,
        "views": len(views),
        "points": len(reconstruction.points),
        "instances": len(instances),
        "total_seconds": total,
        "stages": reporter.stages,
        "notes": reporter.notes,
        "parse_seconds": parse_seconds,
        "query_seconds": query_seconds,
        "mask_views": args.mask_views,
        "reranked": reranked_count,
    }
    (target / "timings.json").write_text(json.dumps(timings, indent=1))


def main() -> None:
    from scenetiq.main import build_models

    args = parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    scenes = args.scenes or manifest["scenes"]
    models = build_models()
    if isinstance(models.query_parser, VLMQueryParser):
        parser = VLMQueryParser(models.query_parser.model, cache_size=PARSE_CACHE_SIZE)
        models = models._replace(query_parser=parser)
    for scene in scenes:
        for run in args.runs:
            target = args.out / run / scene
            if (target / "timings.json").exists() and not args.force:
                print(f"{run}/{scene}: done already", flush=True)
                continue
            target.mkdir(parents=True, exist_ok=True)
            print(f"{run}/{scene}: running", flush=True)
            try:
                run_scene(scene, run, args, models)
                print(f"{run}/{scene}: ok", flush=True)
            except Exception:
                (target / "error.txt").write_text(traceback.format_exc())
                print(f"{run}/{scene}: failed, see error.txt", flush=True)


if __name__ == "__main__":
    main()
