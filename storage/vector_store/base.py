"""向量库接口：存向量、按余弦相似度取 top-k。"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

__all__ = ["VectorStore"]


@runtime_checkable
class VectorStore(Protocol):
    """最小编排：能存、能查、能落盘。"""

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        ...

    def search(self, vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        """返回 [(chunk_id, 相似度)]，按相似度降序。"""
        ...

    def save(self, directory) -> None:
        ...

    def load(self, directory) -> None:
        ...
