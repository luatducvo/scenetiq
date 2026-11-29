import json
import math
from dataclasses import dataclass, field
from typing import Any

from scenetiq.pipeline.models.resident_model import ResidentModel
from scenetiq.pipeline.stages.captioning import CAPTION_PROMPT, CAPTION_SCHEMA

_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
_MAX_PIXELS = 448 * 448
_MAX_NEW_TOKENS = 320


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
            self.grammars[key] = self.compiler.compile_json_schema(json.dumps(schema))
        return self.grammars[key]


class QwenVLCaptioner:
    def __init__(self) -> None:
        self._resident = ResidentModel(self._load)

    def _load(self) -> _LoadedModel:
        import torch
        import xgrammar
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model = AutoModelForImageTextToText.from_pretrained(_MODEL_ID, dtype=torch.bfloat16)
        model = model.to("cuda").eval()
        processor = AutoProcessor.from_pretrained(_MODEL_ID)
        # The mask must cover every logit, so size it by the output layer, which is
        # padded beyond the tokenizer's vocabulary.
        vocab_size = model.get_output_embeddings().weight.shape[0]
        info = xgrammar.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=vocab_size)
        return _LoadedModel(model, processor, xgrammar.GrammarCompiler(info))

    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str:
        import torch
        from xgrammar.contrib.hf import LogitsProcessor

        with self._resident.use() as loaded:
            inputs = loaded.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            with torch.inference_mode():
                generated = loaded.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    # A processor keeps its matcher state, so it serves one generate call only.
                    logits_processor=[LogitsProcessor(loaded.grammar(schema))],
                )
            reply = generated[:, inputs["input_ids"].shape[1] :]
            return loaded.processor.batch_decode(reply, skip_special_tokens=True)[0]

    def describe(self, images: list[Any]) -> str:
        content: list[dict[str, Any]] = [
            {"type": "image", "image": image.resize(fit_pixels(*image.size, _MAX_PIXELS))}
            for image in images
        ]
        content.append({"type": "text", "text": CAPTION_PROMPT})
        return self.generate(content, CAPTION_SCHEMA, _MAX_NEW_TOKENS)
