"""混合检索：BM25 ⊕ Dense，RRF 融合，可选文档过滤。

对外只有 search() 一个入口。BM25 和 dense 是内部两路，不单独暴露成产品模式。

文档过滤为什么重要（实测）：
  两篇文档混在一个索引里时，问中芯的问题会召回茅台的块。
  BM25 recall@5 从 0.80 掉到 0.65；按 doc 过滤后恢复。
  过滤条件有三种来源：外部显式指定（用户选了文档）、自动路由（按文档向量质心猜）、
  以及不过滤。
"""

from __future__ import annotations

from threading import Lock

import numpy as np

from config.settings import Settings
from rag.retriever.base import IndexedChunk, load_chunks
from rag.retriever.bm25 import BM25
from rag.retriever.dense import DenseRetriever
from rag.retriever.fusion import rrf
from rag.schema import Hit

__all__ = ["HybridRetriever"]


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        *,
        pool: int = 50,
        rrf_k: int = 60,
        route_margin: float = 0.02,
    ) -> None:
        self.settings = settings
        self.pool = pool
        self.rrf_k = rrf_k
        self.route_margin = route_margin

        self.chunks: list[IndexedChunk] = load_chunks(settings.index_dir)
        if not self.chunks:
            raise RuntimeError("索引为空，先跑 python -m rag.indexer.build")
        self.by_id = {item.chunk.chunk_id: item for item in self.chunks}
        self.ids = [item.chunk.chunk_id for item in self.chunks]

        self.bm25 = BM25([item.index_text for item in self.chunks])
        self.dense = DenseRetriever(settings, self.ids)

        self.doc_titles: dict[str, str] = {}
        for item in self.chunks:
            self.doc_titles.setdefault(item.chunk.doc_id, item.doc_title)
        self._centroids = self._build_centroids()
        self._vec_cache: dict[str, list[float]] = {}
        self._cache_lock = Lock()

    # ---------- 文档路由 ----------

    def _build_centroids(self) -> dict[str, np.ndarray]:
        """每个文档的向量质心，用来判断「这个问题该在哪篇文档里找」。"""
        matrix = self.dense.store.matrix
        if matrix is None:
            return {}
        groups: dict[str, list[int]] = {}
        for row, item in enumerate(self.chunks):
            groups.setdefault(item.chunk.doc_id, []).append(row)
        centroids: dict[str, np.ndarray] = {}
        for doc_id, rows in groups.items():
            vector = matrix[rows].mean(axis=0)
            norm = float(np.linalg.norm(vector))
            centroids[doc_id] = vector / norm if norm else vector
        return centroids

    def route(self, query: str) -> tuple[str | None, float]:
        """猜这道题属于哪篇文档。返回 (doc_id 或 None, 与第二名的差距)。

        差距太小说明两篇文档都沾边，返回 None 表示不过滤，避免赌错。
        """
        vector = np.asarray(self._encode(query), dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm:
            vector = vector / norm
        scored = sorted(
            ((float(centroid @ vector), doc_id) for doc_id, centroid in self._centroids.items()),
            reverse=True,
        )
        if not scored:
            return None, 0.0
        if len(scored) == 1:
            return scored[0][1], 1.0
        margin = scored[0][0] - scored[1][0]
        return (scored[0][1] if margin >= self.route_margin else None), margin

    # ---------- 检索 ----------

    def _encode(self, query: str) -> list[float]:
        with self._cache_lock:
            if query in self._vec_cache:
                return self._vec_cache[query]
        vector = self.dense.encode(query)
        with self._cache_lock:
            if len(self._vec_cache) > 256:
                self._vec_cache.clear()
            return self._vec_cache.setdefault(query, vector)

    def _allowed_ids(self, doc_id: str | None) -> set[str] | None:
        if not doc_id:
            return None
        return {item.chunk.chunk_id for item in self.chunks if item.chunk.doc_id == doc_id}

    def channels(
        self,
        query: str,
        *,
        doc_id: str | None = None,
    ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """返回 (BM25 排名, Dense 排名)。评测诊断用，不对外用于产品。"""
        allowed = self._allowed_ids(doc_id)

        fetch = len(self.ids) if allowed else self.pool
        bm25_hits = [(self.ids[i], score) for i, score in self.bm25.search(query, k=fetch)]
        if allowed:
            bm25_hits = [hit for hit in bm25_hits if hit[0] in allowed]
        bm25_hits = bm25_hits[: self.pool]

        dense_hits = self.dense.search_vector(self._encode(query), k=self.pool, allowed=allowed)
        return bm25_hits, dense_hits

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        doc_id: str | None = None,
        auto_route: bool = False,
    ) -> list[Hit]:
        if doc_id is None and auto_route:
            doc_id, _margin = self.route(query)

        bm25_hits, dense_hits = self.channels(query, doc_id=doc_id)
        fused = rrf([bm25_hits, dense_hits], k=self.rrf_k)[:k]
        return [
            Hit(chunk=self.by_id[chunk_id].chunk, score=score, source="hybrid")
            for chunk_id, score in fused
        ]
