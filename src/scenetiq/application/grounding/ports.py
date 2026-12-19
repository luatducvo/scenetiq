from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from scenetiq.domain.arrays import FloatArray


@dataclass(frozen=True)
class GenerationStats:
    replies: int = 0
    batches: int = 0
    prompt_tokens: int = 0
    new_tokens: int = 0
    prefill_seconds: float = 0.0
    seconds: float = 0.0
    cost_usd: float = 0.0

    def __add__(self, other: GenerationStats) -> GenerationStats:
        return GenerationStats(
            self.replies + other.replies,
            self.batches + other.batches,
            self.prompt_tokens + other.prompt_tokens,
            self.new_tokens + other.new_tokens,
            self.prefill_seconds + other.prefill_seconds,
            self.seconds + other.seconds,
            self.cost_usd + other.cost_usd,
        )

    def summary(self) -> str:
        decoding = self.seconds - self.prefill_seconds
        rate = self.new_tokens / decoding if decoding > 0 else 0.0
        cost = f", {self.cost_usd:.4f} USD" if self.cost_usd else ""
        return (
            f"{self.replies} replies in {self.batches} batches, {self.prompt_tokens} prompt "
            f"tokens, {self.new_tokens} new tokens, {self.seconds:.1f} s "
            f"({self.prefill_seconds:.1f} s prefill, {rate:.1f} new tokens/s){cost}"
        )


@dataclass(frozen=True)
class GenerationResult:
    replies: list[str]
    stats: GenerationStats


class Captioner(Protocol):
    def describe_many(self, image_sets: list[list[Any]]) -> GenerationResult: ...


class DocumentEncoder(Protocol):
    def encode_documents(self, texts: list[str]) -> FloatArray: ...


class ImageEncoder(Protocol):
    def encode_images(self, images: list[Any]) -> FloatArray: ...


class SchemaGenerator(Protocol):
    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str: ...

    def generate_many(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ) -> GenerationResult: ...
