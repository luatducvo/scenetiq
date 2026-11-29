from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from fastapi import FastAPI

from scenetiq.api.app import create_app
from scenetiq.config import Settings

if TYPE_CHECKING:
    from scenetiq.pipeline.model_pipeline import ModelPipeline
    from scenetiq.pipeline.models.qwen3_embedding import Qwen3TextEmbedder
    from scenetiq.pipeline.models.siglip2 import SigLIP2Encoder
    from scenetiq.query.parser import VLMQueryParser


class Components(NamedTuple):
    pipeline: ModelPipeline
    text_encoder: SigLIP2Encoder
    caption_encoder: Qwen3TextEmbedder
    query_parser: VLMQueryParser


def build_components() -> Components:
    from scenetiq.pipeline.model_pipeline import ModelPipeline
    from scenetiq.pipeline.models.qwen3_embedding import Qwen3TextEmbedder
    from scenetiq.pipeline.models.qwen3_vl import QwenVLCaptioner
    from scenetiq.pipeline.models.siglip2 import SigLIP2Encoder
    from scenetiq.query.parser import VLMQueryParser

    encoder = SigLIP2Encoder()  # one model for Instance crops and Query text
    caption_encoder = Qwen3TextEmbedder()  # Descriptions, Queries
    # One vision-language model for Captioning and the Query parser; it stays loaded.
    captioner = QwenVLCaptioner()
    pipeline = ModelPipeline(encoder, captioner, caption_encoder)
    return Components(pipeline, encoder, caption_encoder, VLMQueryParser(captioner))


def build_app() -> FastAPI:
    return create_app(Settings.from_env(), *build_components())
