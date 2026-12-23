"""在混合检索之后精排，保留原始证据和引用位置。

    hybrid = HybridRetriever(settings)
    searcher = RerankedRetriever(hybrid, CrossEncoderReranker(settings))
    hits = searcher.search("贵州茅台2022年营业收入是多少？", k=5)
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from rag.reranker.base import RerankCandidate, Reranker
from rag.schema import Hit

if TYPE_CHECKING:
    from rag.retriever.hybrid import HybridRetriever

__all__ = ["RerankedRetriever"]

log = logging.getLogger(__name__)


class RerankedRetriever:
    """复用 HybridRetriever 的路由、召回和索引，评测时设置 fallback=False。"""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        *,
        candidate_k: int | None = None,
        fallback: bool = True,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        if candidate_k is None:
            candidate_k = retriever.settings.rerank_candidate_k
        if candidate_k < 1:
            raise ValueError("candidate_k 必须 >= 1")
        self.candidate_k = candidate_k
        self.fallback = fallback

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        doc_id: str | None = None,
        auto_route: bool = False,
    ) -> list[Hit]:
        if k < 0:
            raise ValueError("k 不能为负数")
        if k == 0:
            return []
        if not query.strip():
            raise ValueError("query 不能为空")

        hits = self.retriever.search(
            query, k=max(k, self.candidate_k), doc_id=doc_id, auto_route=auto_route
        )
        # 显式指定了不存在的文档时，不能把其他文档的内容发给精排服务。
        if doc_id is not None:
            hits = [hit for hit in hits if hit.chunk.doc_id == doc_id]
        return self.rerank_hits(query, hits)[:k]

    def rerank_hits(self, query: str, hits: Sequence[Hit]) -> list[Hit]:
        """对一批已有候选完整排序，供 search 和前后对照评测共用。"""
        if not hits:
            return []

        candidates = [
            RerankCandidate(
                id=hit.chunk.chunk_id,
                text=self.retriever.by_id[hit.chunk.chunk_id].index_text,
            )
            for hit in hits
        ]
        try:
            # 取回全量分数，再按原始顺序做稳定排序，避免在同分处提前截断。
            ranked = self.reranker.rerank(query, candidates, top_k=None)
            scores = dict(ranked)
            if (
                len(ranked) != len(hits)
                or len(scores) != len(hits)
                or any(c.id not in scores for c in candidates)
                or any(not math.isfinite(s) for s in scores.values())
            ):
                raise RuntimeError("精排结果与候选不匹配或分数无效")
        except (RuntimeError, OSError) as exc:
            if not self.fallback:
                raise
            log.warning("精排失败 (%s)，保留混合检索原排名", type(exc).__name__)
            return list(hits)

        ordered = sorted(hits, key=lambda hit: scores[hit.chunk.chunk_id], reverse=True)
        return [
            Hit(chunk=hit.chunk, score=scores[hit.chunk.chunk_id], source="rerank")
            for hit in ordered
        ]
