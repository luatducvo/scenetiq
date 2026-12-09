import json
import math
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from scenetiq.grounding.captioning import (
    CAPTION_MAX_NEW_TOKENS,
    CAPTION_PROMPT,
    CAPTION_SCHEMA,
    Described,
    GenerationStats,
)
from scenetiq.models.gpu_memory import free_gpu_memory
from scenetiq.models.resident_model import ResidentModel

_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
_MAX_PIXELS = 448 * 448


def fit_pixels(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    if width * height <= max_pixels:
        return width, height
    scale = math.sqrt(max_pixels / (width * height))
    return max(1, math.floor(width * scale)), max(1, math.floor(height * scale))


@dataclass
class _LoadedModel:
    model: Any
    processor: Any
    compiler: Any
    grammars: dict[str, Any] = field(default_factory=dict)

    def grammar(self, schema: dict[str, Any]) -> Any:
        key = json.dumps(schema, sort_keys=True)
        if key not in self.grammars:
            self.grammars[key] = self.compiler.compile_json_schema(
                json.dumps(schema), any_whitespace=False
            )
        return self.grammars[key]


class Qwen3VL:
    def __init__(self) -> None:
        self._resident = ResidentModel(self._load, _move)
        self._batch_limits: dict[str, int] = {}

    @contextmanager
    def parked(self) -> Generator[None]:
        with self._resident.parked():
            yield

    def _load(self) -> _LoadedModel:
        import torch
        import xgrammar
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model = AutoModelForImageTextToText.from_pretrained(_MODEL_ID, dtype=torch.bfloat16)
        model = model.to("cuda").eval()
        processor = AutoProcessor.from_pretrained(_MODEL_ID)
        processor.tokenizer.padding_side = "left"
        vocab_size = model.get_output_embeddings().weight.shape[0]
        info = xgrammar.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
        return _LoadedModel(model, processor, xgrammar.GrammarCompiler(info))

    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str:
        replies, _ = self._generate([content], schema, max_new_tokens)
        return replies[0]

    def generate_many(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ) -> list[str]:
        return self._generate_fitting(contents, schema, max_new_tokens).replies

    def _generate_fitting(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ) -> Described:
        import torch

        if not contents:
            return Described([], GenerationStats())
        key = json.dumps(schema, sort_keys=True)
        limit = self._batch_limits.get(key, len(contents))
        if len(contents) > limit:
            parts = [
                self._generate_fitting(contents[i : i + limit], schema, max_new_tokens)
                for i in range(0, len(contents), limit)
            ]
            return Described(
                [r for p in parts for r in p.replies],
                sum((p.stats for p in parts), GenerationStats()),
            )
        try:
            replies, stats = self._generate(contents, schema, max_new_tokens)
        except torch.OutOfMemoryError:
            if len(contents) == 1:
                raise
            torch.cuda.empty_cache()
            self._batch_limits[key] = len(contents) // 2
            logger.warning(
                "Generating {} replies at once ran out of GPU memory; batches of {} from now on",
                len(contents),
                len(contents) // 2,
            )
            return self._generate_fitting(contents, schema, max_new_tokens)
        return Described(replies, stats)

    def _generate(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ) -> tuple[list[str], GenerationStats]:
        import torch
        from xgrammar.contrib.hf import LogitsProcessor

        with self._resident.use() as loaded:
            started = time.perf_counter()
            inputs = loaded.processor.apply_chat_template(
                [[{"role": "user", "content": content}] for content in contents],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            ).to("cuda")
            clock = _first_step_clock()
            with torch.inference_mode():
                generated = loaded.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    logits_processor=[clock, LogitsProcessor(loaded.grammar(schema))],
                )
            reply = generated[:, inputs["input_ids"].shape[1] :]
            replies = loaded.processor.batch_decode(reply, skip_special_tokens=True)
            pad = loaded.processor.tokenizer.pad_token_id
            new_tokens = int((reply != pad).sum()) if pad is not None else reply.numel()
            prompt_tokens = int(inputs["attention_mask"].sum())
            seconds = time.perf_counter() - started
        prefill = (clock.at - started) if clock.at is not None else 0.0
        return replies, GenerationStats(
            len(replies), 1, prompt_tokens, new_tokens, prefill, seconds
        )

    def describe_many(self, image_sets: list[list[Any]]) -> Described:
        if not image_sets:
            return Described([], GenerationStats())
        contents: list[list[dict[str, Any]]] = [
            [
                *(
                    {"type": "image", "image": image.resize(fit_pixels(*image.size, _MAX_PIXELS))}
                    for image in images
                ),
                {"type": "text", "text": CAPTION_PROMPT},
            ]
            for images in image_sets
        ]
        return self._generate_fitting(contents, CAPTION_SCHEMA, CAPTION_MAX_NEW_TOKENS)


def _move(loaded: _LoadedModel, device: str) -> None:
    loaded.model.to(device)
    free_gpu_memory()


def _first_step_clock() -> Any:
    import torch
    from transformers import LogitsProcessor

    class FirstStepClock(LogitsProcessor):
        at: float | None = None

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if self.at is None:
                torch.cuda.synchronize()
                self.at = time.perf_counter()
            return scores

    return FirstStepClock()
