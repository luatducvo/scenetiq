from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np

from scenetiq.domain.arrays import FloatArray
from scenetiq.infrastructure.models.gpu_memory import free_gpu_memory
from scenetiq.infrastructure.models.resident_model import ResidentModel

_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
_QUERY_INSTRUCTION = (
    "Given a description of an object in a scene, retrieve the caption of that object"
)
_BATCH_SIZE = 32
_MAX_LENGTH = 256


def _load() -> tuple[Any, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID, padding_side="left")
    model = AutoModel.from_pretrained(_MODEL_ID, dtype=torch.bfloat16)
    return model.to("cuda").eval(), tokenizer


def _move(loaded: tuple[Any, Any], device: str) -> None:
    loaded[0].to(device)
    free_gpu_memory()


class Qwen3Embedder:
    def __init__(self) -> None:
        self._resident = ResidentModel(_load, _move)

    @contextmanager
    def parked(self) -> Generator[None]:
        with self._resident.parked():
            yield

    def _encode(self, texts: list[str]) -> FloatArray:
        with self._resident.use() as (model, tokenizer):
            return self._encode_with(model, tokenizer, texts)

    def _encode_with(self, model: Any, tokenizer: Any, texts: list[str]) -> FloatArray:
        import torch

        out: list[np.ndarray] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = tokenizer(
                texts[start : start + _BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=_MAX_LENGTH,
                return_tensors="pt",
            ).to("cuda")
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state[:, -1].float()
            out.append(torch.nn.functional.normalize(hidden, dim=-1).cpu().numpy())
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    def encode_documents(self, texts: list[str]) -> FloatArray:
        return self._encode(texts)

    def encode_query(self, text: str) -> FloatArray:
        prompt = f"Instruct: {_QUERY_INSTRUCTION}\nQuery:{text.strip()}"
        return self._encode([prompt])[0]
