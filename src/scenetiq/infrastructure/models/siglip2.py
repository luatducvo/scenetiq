from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np

from scenetiq.domain.arrays import FloatArray
from scenetiq.infrastructure.models.gpu_memory import free_gpu_memory
from scenetiq.infrastructure.models.resident_model import ResidentModel

MAX_TEXT_TOKENS = 64

_MODEL_ID = "google/siglip2-giant-opt-patch16-384"
_PROMPT = "This is a photo of {}."
_PROMPT_MAX_WORDS = 4
_BATCH_SIZE = 64


def siglip_query_text(text: str) -> str:
    text = text.strip()
    if 0 < len(text.split()) <= _PROMPT_MAX_WORDS:
        text = _PROMPT.format(text)
    return text.lower()


def _load() -> tuple[Any, Any]:
    import torch
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(_MODEL_ID, dtype=torch.bfloat16).to("cuda")
    return model.eval(), AutoProcessor.from_pretrained(_MODEL_ID)


def _move(loaded: tuple[Any, Any], device: str) -> None:
    loaded[0].to(device)
    free_gpu_memory()


class SigLIP2:
    def __init__(self) -> None:
        self._resident = ResidentModel(_load, _move)

    @contextmanager
    def parked(self) -> Generator[None]:
        with self._resident.parked():
            yield

    def encode_images(self, images: list[Any]) -> FloatArray:
        with self._resident.use() as (model, processor):
            return self._encode_images(model, processor, images)

    def _encode_images(self, model: Any, processor: Any, images: list[Any]) -> FloatArray:
        import torch

        out: list[np.ndarray] = []
        for start in range(0, len(images), _BATCH_SIZE):
            batch = images[start : start + _BATCH_SIZE]
            inputs = processor(images=batch, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                feats = model.get_image_features(**inputs).pooler_output.float()
            feats = torch.nn.functional.normalize(feats, dim=-1)
            out.append(feats.cpu().numpy())
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    def encode_text(self, text: str) -> FloatArray:
        with self._resident.use() as (model, processor):
            return self._encode_text(model, processor, text)

    def _encode_text(self, model: Any, processor: Any, text: str) -> FloatArray:
        import torch

        query = siglip_query_text(text)
        inputs = processor(
            text=[query],
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_TOKENS,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            feats = model.get_text_features(**inputs).pooler_output.float()
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats[0].cpu().numpy().astype(np.float32)
