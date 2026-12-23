"""向量检索：查询 -> 向量 -> 余弦 top-k。"""

from __future__ import annotations

from typing import Iterable, Sequence

from config.settings import Settings
from rag.embedding.api import ApiEmbedder
from storage.vector_store.numpy_store import NumpyVectorStore

__all__ = ["DenseRetriever"]


class DenseRetriever:
    def __init__(self, settings: Settings, expected_ids: Sequence[str] | None = None) -> None:
        self.embedder = ApiEmbedder(settings)
        self.store = NumpyVectorStore()
        self.store.load(settings.index_dir)
        if expected_ids is not None and self.store.size != len(expected_ids):
            raise RuntimeError(
                f"向量条数 {self.store.size} 与索引块数 {len(expected_ids)} 不一致，"
                f"重新跑 python -m rag.indexer.vectors"
            )

    def encode(self, query: str) -> list[float]:
        """查询只编码一次，路由和检索共用，避免重复调 API。"""
        return self.embedder.encode_one(query)

    def search_vector(
        self,
        vector: Sequence[float],
        k: int = 50,
        allowed: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        allow = set(allowed) if allowed is not None else None
        # 过滤时先取全量再筛，否则 top-k 里可能一个都不在允许集合内
        fetch = self.store.size if allow is not None else k
        hits = self.store.search(vector, k=fetch)
        if allow is not None:
            hits = [(cid, score) for cid, score in hits if cid in allow]
        return hits[:k]

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        return self.search_vector(self.encode(query), k=k)
