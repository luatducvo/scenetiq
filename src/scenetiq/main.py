from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from scenetiq.api.dependencies import Models, require_token
from scenetiq.api.routes import captures, jobs, queries, scenes, system
from scenetiq.application.jobs.job_runner import JobRunner
from scenetiq.config import Settings
from scenetiq.infrastructure.logging_setup import configure_logging
from scenetiq.storage.scene_store import SceneStore


def build_models() -> Models:
    from scenetiq.application.grounding.captioning import VLMCaptioner
    from scenetiq.application.grounding.grounding_layer import GroundingLayer
    from scenetiq.application.grounding.query.label_gate import VLMLabelMatcher
    from scenetiq.application.grounding.query.query_answerer import QueryModels
    from scenetiq.application.grounding.query.query_parser import VLMQueryParser
    from scenetiq.application.grounding.query.reranker import VLMReranker
    from scenetiq.application.jobs.model_pipeline import ModelPipeline
    from scenetiq.application.perception.perception_layer import PerceptionLayer
    from scenetiq.application.reconstruction.reconstruction_layer import ReconstructionLayer
    from scenetiq.infrastructure.models.da3_reconstructor import DA3Reconstructor
    from scenetiq.infrastructure.models.geocalib_up_estimator import GeoCalibUpEstimator
    from scenetiq.infrastructure.models.open3d_plane_finder import Open3DPlaneFinder
    from scenetiq.infrastructure.models.qwen3_embedding import Qwen3Embedder
    from scenetiq.infrastructure.models.qwen3_vl import Qwen3VL
    from scenetiq.infrastructure.models.resident_model import ResidentModelPool
    from scenetiq.infrastructure.models.sam2_masker import SAM2Masker
    from scenetiq.infrastructure.models.siglip2 import SigLIP2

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


def create_app(settings: Settings, models: Models) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        store = SceneStore(settings.storage_root)
        interrupted = store.fail_unfinished_jobs()
        if interrupted:
            logger.warning("{} unfinished job(s) marked failed after a restart", interrupted)
        app.state.store = store
        app.state.runner = JobRunner(store, models.pipeline)
        logger.info("SceneTIQ started; storage root {}", settings.storage_root.resolve())
        yield
        app.state.runner.join(timeout=5)
        store.close()
        logger.info("SceneTIQ stopped")

    app = FastAPI(title="SceneTIQ", lifespan=lifespan, dependencies=[Depends(require_token)])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.models = models
    for module in (system, captures, scenes, jobs, queries):
        app.include_router(module.router)
    return app


def build_app() -> FastAPI:
    configure_logging()
    settings = Settings.from_env()
    return create_app(settings, build_models())
