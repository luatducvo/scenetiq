from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from loguru import logger

from scenetiq.bootstrap import Models, build_backend, build_models
from scenetiq.config import Settings
from scenetiq.infrastructure.logging_setup import configure_logging
from scenetiq.infrastructure.storage.sqlite_scene_repository import SqliteSceneRepository
from scenetiq.presentation.api.dependencies import require_token
from scenetiq.presentation.api.error_handlers import add_error_handlers
from scenetiq.presentation.api.routes import captures, jobs, queries, scenes, system


def create_app(settings: Settings, models: Models) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        scene_repository = SqliteSceneRepository(settings.storage_root)
        interrupted = scene_repository.fail_unfinished_jobs()
        if interrupted:
            logger.warning("{} unfinished job(s) marked failed after a restart", interrupted)
        app.state.backend = build_backend(settings, models, scene_repository)
        logger.info("SceneTIQ started; storage root {}", settings.storage_root.resolve())
        yield
        app.state.backend.runner.join(timeout=5)
        scene_repository.close()
        logger.info("SceneTIQ stopped")

    app = FastAPI(title="SceneTIQ", lifespan=lifespan, dependencies=[Depends(require_token)])
    app.add_middleware(GZipMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    add_error_handlers(app)
    for module in (system, captures, scenes, jobs, queries):
        app.include_router(module.router)
    return app


def build_app() -> FastAPI:
    configure_logging()
    settings = Settings.from_env()
    return create_app(settings, build_models(settings.openrouter_api_key))
