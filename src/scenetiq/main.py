from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from scenetiq.api.dependencies import Models, require_token
from scenetiq.api.routes import captures, jobs, queries, scenes, system
from scenetiq.config import Settings
from scenetiq.jobs import JobRunner
from scenetiq.log import configure_logging
from scenetiq.storage.scene_store import SceneStore


def build_models() -> Models:
    from scenetiq.pipeline.model_pipeline import ModelPipeline
    from scenetiq.pipeline.models.qwen3_embedding import Qwen3Embedder
    from scenetiq.pipeline.models.qwen3_vl import Qwen3VL
    from scenetiq.pipeline.models.siglip2 import SigLIP2
    from scenetiq.pipeline.stages.alignment import GeoCalibUpEstimator
    from scenetiq.pipeline.stages.masking import SAM2Masker
    from scenetiq.pipeline.stages.reconstructing import DA3Reconstructor
    from scenetiq.query.labels import VLMLabelMatcher
    from scenetiq.query.parser import VLMQueryParser

    siglip = SigLIP2()
    embedder = Qwen3Embedder()
    qwen_vl = Qwen3VL()
    pipeline = ModelPipeline(
        DA3Reconstructor(), SAM2Masker(), GeoCalibUpEstimator(), siglip, qwen_vl, embedder
    )
    return Models(pipeline, siglip, embedder, VLMQueryParser(qwen_vl), VLMLabelMatcher(qwen_vl))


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
    return create_app(Settings.from_env(), build_models())
