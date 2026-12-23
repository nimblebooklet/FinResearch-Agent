"""压缩器的公开契约。所有位置均为 Document.text 的绝对字符偏移。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag.schema import Chunk, Hit


@dataclass(frozen=True, slots=True)
class CompressionConfig:
    max_tokens: int = 2000
    neighbor_sentences: int = 1
    min_text_chars: int = 150
    context_lookback: int = 1
    safety_margin: float = 0.15

    def __post_init__(self) -> None:
        for value in (self.max_tokens, self.neighbor_sentences, self.min_text_chars,
                      self.context_lookback):
            if type(value) is not int or value < 0:
                raise ValueError("预算、窗口大小和字符阈值必须是非负整数")
        if not 0 <= self.safety_margin < 1:
            raise ValueError("safety_margin 必须在 [0, 1) 范围内")


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    chunk_id: str
    doc_id: str
    page: int
    start: int
    end: int
    text: str

    @classmethod
    def take(cls, chunk: Chunk, start: int = 0, end: int | None = None) -> EvidenceSpan:
        end = len(chunk.text) if end is None else end
        if not 0 <= start < end <= len(chunk.text):
            raise ValueError("原文片段越界或为空")
        return cls(chunk.chunk_id, chunk.doc_id, chunk.page,
                   chunk.start + start, chunk.start + end, chunk.text[start:end])


@dataclass(frozen=True, slots=True)
class CompressedEvidence:
    evidence_id: str
    chunk_id: str
    doc_id: str
    doc_title: str
    page: int
    section: str
    kind: str
    text: str
    spans: tuple[EvidenceSpan, ...]
    rank: int
    score: float
    source: str
    token_count: int
    # 只有未取得表头原文的孤立续表，才使用这个元数据字段。
    metadata_header: str = ""


@dataclass(frozen=True, slots=True)
class CompressedContext:
    query: str
    evidences: tuple[CompressedEvidence, ...]
    context_text: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    token_count_method: str
    budget_exhausted: bool


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class Compressor(Protocol):
    def compress(
        self, query: str, hits: Sequence[Hit], *, max_tokens: int | None = None
    ) -> CompressedContext: ...
