from typing import NamedTuple

from scenetiq.application.grounding.captioning import VLMCaptioner
from scenetiq.application.grounding.grounding_layer import GroundingLayer
from scenetiq.application.grounding.query.label_gate import VLMLabelMatcher
from scenetiq.application.grounding.query.query_answerer import QueryAnswerer, QueryModels
from scenetiq.application.grounding.query.query_parser import VLMQueryParser
from scenetiq.application.grounding.query.reranker import VLMReranker
from scenetiq.application.jobs.job_runner import JobRunner
from scenetiq.application.jobs.model_pipeline import ModelPipeline
from scenetiq.application.jobs.ports import Pipeline
from scenetiq.application.perception.perception_layer import PerceptionLayer
from scenetiq.application.reconstruction.reconstruction_layer import ReconstructionLayer
from scenetiq.application.use_cases.cancel_job import CancelJob
from scenetiq.application.use_cases.create_scene import CreateScene
from scenetiq.application.use_cases.delete_scene import DeleteScene
from scenetiq.application.use_cases.query_scene import QueryScene
from scenetiq.application.use_cases.upload_capture import AddView, StartCapture
from scenetiq.config import Settings
from scenetiq.infrastructure.models.da3_reconstructor import DA3Reconstructor
from scenetiq.infrastructure.models.geocalib_up_estimator import GeoCalibUpEstimator
from scenetiq.infrastructure.models.open3d_plane_finder import Open3DPlaneFinder
from scenetiq.infrastructure.models.qwen3_embedding import Qwen3Embedder
from scenetiq.infrastructure.models.qwen3_vl import Qwen3VL
from scenetiq.infrastructure.models.resident_model import ResidentModelPool
from scenetiq.infrastructure.models.sam2_masker import SAM2Masker
from scenetiq.infrastructure.models.siglip2 import SigLIP2
from scenetiq.infrastructure.storage.file_capture_repository import FileCaptureRepository
from scenetiq.infrastructure.storage.file_reconstruction_repository import (
    FileReconstructionRepository,
)
from scenetiq.infrastructure.storage.sqlite_scene_repository import SqliteSceneRepository
from scenetiq.presentation.api.dependencies import Backend


class Models(NamedTuple):
    pipeline: Pipeline
    query: QueryModels


def build_models() -> Models:
    siglip = SigLIP2()
    embedder = Qwen3Embedder()
    qwen_vl = Qwen3VL()
    pipeline = ModelPipeline(
        ReconstructionLayer(DA3Reconstructor(), GeoCalibUpEstimator(), Open3DPlaneFinder()),
        PerceptionLayer(SAM2Masker()),
        GroundingLayer(siglip, VLMCaptioner(qwen_vl), embedder),
        ResidentModelPool(siglip, embedder, qwen_vl),
    )
    return Models(
        pipeline,
        QueryModels(
            siglip,
            embedder,
            VLMQueryParser(qwen_vl),
            VLMLabelMatcher(qwen_vl),
            VLMReranker(qwen_vl),
        ),
    )


def build_backend(settings: Settings, models: Models, scenes: SqliteSceneRepository) -> Backend:
    captures = FileCaptureRepository(settings.storage_root)
    reconstructions = FileReconstructionRepository(settings.storage_root)
    runner = JobRunner(scenes, reconstructions, models.pipeline)
    return Backend(
        scenes=scenes,
        reconstructions=reconstructions,
        runner=runner,
        start_capture=StartCapture(captures, runner, settings.min_views, settings.max_views),
        add_view=AddView(captures),
        create_scene=CreateScene(scenes, captures, reconstructions, runner, settings.view_stride),
        delete_scene=DeleteScene(scenes, reconstructions),
        cancel_job=CancelJob(scenes, runner),
        query_scene=QueryScene(scenes, reconstructions, QueryAnswerer(models.query)),
    )
