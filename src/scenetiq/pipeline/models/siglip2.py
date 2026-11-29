import logging
import threading
from typing import Any

import numpy as np

from scenetiq.domain.scene import FloatArray
from scenetiq.query.ranking import QUERY_LOGGER

MAX_TEXT_TOKENS = 64

_MODEL_ID = "google/siglip2-giant-opt-patch16-384"
_PROMPT = "This is a photo of {}."
_PROMPT_MAX_WORDS = 4
_BATCH_SIZE = 64

_logger = logging.getLogger(QUERY_LOGGER)


def siglip_query_text(text: str) -> str:
    text = text.strip()
    if 0 < len(text.split()) <= _PROMPT_MAX_WORDS:
        text = _PROMPT.format(text)
    return text.lower()


class SigLIP2Encoder:
    def __init__(self) -> None:
        self._model: Any = None
        self._processor: Any = None
        self._load_lock = threading.Lock()

    def _load(self) -> tuple[Any, Any]:
        with self._load_lock:
            if self._model is None:
                import torch
                from transformers import AutoModel, AutoProcessor

                model = AutoModel.from_pretrained(_MODEL_ID, dtype=torch.bfloat16).to("cuda")
                model.eval()
                self._processor = AutoProcessor.from_pretrained(_MODEL_ID)
                self._model = model
            return self._model, self._processor

    def encode_images(self, images: list[Any]) -> FloatArray:
        import torch

        model, processor = self._load()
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

    def encode(self, text: str) -> FloatArray:
        import torch

        model, processor = self._load()
        query = siglip_query_text(text)
        length = len(processor.tokenizer(query)["input_ids"])
        if length > MAX_TEXT_TOKENS:
            # The Caption channel still sees the whole Query; never log its text.
            _logger.info("siglip query truncated to %d tokens (had %d)", MAX_TEXT_TOKENS, length)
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
