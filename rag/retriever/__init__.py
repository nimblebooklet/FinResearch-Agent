"""检索层：读索引 -> 召回 -> 融合。

对外只有一个入口 HybridRetriever.search()。BM25 和 dense 是它内部的两路，
不单独对外暴露——产品里没有"只用 BM25"这个模式。
"""

from __future__ import annotations

from rag.retriever.base import IndexedChunk, load_chunks
from rag.retriever.hybrid import HybridRetriever

__all__ = ["HybridRetriever", "IndexedChunk", "load_chunks"]
