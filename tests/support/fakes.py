from typing import Any

import numpy as np
import numpy.typing as npt

from scenetiq.domain.query import ParsedQuery, QueryParseError
from scenetiq.domain.scene import FloatArray


class FakeTextEncoder:
    def __init__(self, vectors: dict[str, FloatArray]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    def encode(self, text: str) -> FloatArray:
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


class FakeGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any], int]] = []

    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str:
        self.calls.append((content, schema, max_new_tokens))
        return self.reply


class FakeUpEstimator:
    def __init__(self, ups: npt.ArrayLike) -> None:
        self.ups = np.asarray(ups, dtype=np.float32)
        self.calls: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]] = []

    def estimate(
        self, images: npt.NDArray[np.uint8], focals: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        self.calls.append((images, focals))
        return self.ups
