import threading
from typing import Any

import numpy as np

from scenetiq.domain.scene import FloatArray

_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
_QUERY_INSTRUCTION = (
    "Given a description of an object in a scene, retrieve the caption of that object"
)
_BATCH_SIZE = 32
_MAX_LENGTH = 256


class Qwen3TextEmbedder:
    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_lock = threading.Lock()

    def _load(self) -> tuple[Any, Any]:
        with self._load_lock:
            if self._model is None:
                import torch
                from transformers import AutoModel, AutoTokenizer

                # Left padding puts every sequence's last token in the last column.
                self._tokenizer = AutoTokenizer.from_pretrained(_MODEL_ID, padding_side="left")
                model = AutoModel.from_pretrained(_MODEL_ID, dtype=torch.bfloat16)
                self._model = model.to("cuda").eval()
            return self._model, self._tokenizer

    def _encode(self, texts: list[str]) -> FloatArray:
        import torch

        model, tokenizer = self._load()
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
