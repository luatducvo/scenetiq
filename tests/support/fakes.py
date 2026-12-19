from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from scenetiq.application.grounding.ports import GenerationResult, GenerationStats
from scenetiq.application.reconstruction.ports import PlaneCandidate
from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.job import Stage
from scenetiq.domain.query import ParsedQuery, QueryParseError


class FakeTextEncoder:
    def __init__(self, vectors: dict[str, FloatArray]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    def encode_text(self, text: str) -> FloatArray:
        self.calls.append(text)
        return self.vectors[text]


class FakeQueryEncoder:
    def __init__(self, vectors: dict[str, FloatArray]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    def encode_query(self, text: str) -> FloatArray:
        self.calls.append(text)
        return self.vectors[text]


class FakeDocumentEncoder:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> FloatArray:
        self.calls.append(list(texts))
        return np.eye(len(texts), self.dimension, dtype=np.float32)


class FakeQueryParser:
    def __init__(self, result: ParsedQuery | QueryParseError) -> None:
        self.result = result
        self.calls: list[str] = []

    def parse(self, text: str) -> ParsedQuery:
        self.calls.append(text)
        if isinstance(self.result, QueryParseError):
            raise self.result
        return self.result


class FakeCaptioner:
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[list[list[Any]]] = []

    def describe_many(self, image_sets: list[list[Any]]) -> GenerationResult:
        self.calls.append(image_sets)
        replies = [self.replies[images[0]] for images in image_sets]
        return GenerationResult(
            replies, GenerationStats(len(replies), 1, 100, 10 * len(replies), 0.1, 1.0)
        )


class FakeLabelMatcher:
    def __init__(self, answers: dict[str, set[str]]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def matching_labels(self, category: str, labels: Sequence[str]) -> frozenset[str]:
        self.calls.append((category, tuple(labels)))
        return frozenset(self.answers.get(category, set()) & set(labels))


class FakeReranker:
    def __init__(self, choice: int | None) -> None:
        self.choice = choice
        self.calls: list[tuple[str, list[bytes]]] = []

    def choose(self, text: str, crops: Sequence[bytes]) -> int | None:
        self.calls.append((text, list(crops)))
        return self.choice


class FakeGenerator:
    def __init__(self, reply: str | Callable[[str, dict[str, Any]], str]) -> None:
        self.reply = reply
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any], int]] = []

    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str:
        self.calls.append((content, schema, max_new_tokens))
        if isinstance(self.reply, str):
            return self.reply
        return self.reply(content[-1]["text"], schema)

    def generate_many(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ) -> GenerationResult:
        replies = [self.generate(c, schema, max_new_tokens) for c in contents]
        return GenerationResult(replies, GenerationStats(len(replies), 1))


class FakeUpEstimator:
    def __init__(self, ups: npt.ArrayLike) -> None:
        self.ups = np.asarray(ups, dtype=np.float32)
        self.calls: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]] = []

    def estimate(
        self, images: npt.NDArray[np.uint8], focals: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        self.calls.append((images, focals))
        return self.ups


class FakePlaneFinder:
    def __init__(self, planes: Sequence[PlaneCandidate] = ()) -> None:
        self.planes = list(planes)

    def find(self, points: FloatArray, min_fraction: float) -> list[PlaneCandidate]:
        return self.planes


class FakeReporter:
    def __init__(self) -> None:
        self.stages: list[Stage] = []
        self.notes: list[str] = []

    def stage(self, stage: Stage) -> None:
        self.stages.append(stage)

    def checkpoint(self) -> None:
        return None

    def progress(self, total: int) -> Callable[[], None]:
        return lambda: None

    def note(self, message: str) -> None:
        self.notes.append(message)
