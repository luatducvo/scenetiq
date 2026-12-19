from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.query import ParsedQuery


class ImageTextEncoder(Protocol):
    def encode_text(self, text: str) -> FloatArray: ...


class CaptionQueryEncoder(Protocol):
    def encode_query(self, text: str) -> FloatArray: ...


class QueryParser(Protocol):
    def parse(self, text: str) -> ParsedQuery: ...


class LabelMatcher(Protocol):
    def matching_labels(self, category: str, labels: Sequence[str]) -> frozenset[str]: ...


class Reranker(Protocol):
    def choose(self, text: str, crops: Sequence[bytes]) -> int | None: ...
