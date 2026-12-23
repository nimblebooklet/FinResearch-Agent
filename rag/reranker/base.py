"""重排器契约：对已召回的候选做 query-candidate 相关性精排。

重排器不负责召回，也不决定最终要保留多少条给答案生成。
候选必须同时带原始 id 和用于打分的文本：
  - id 用来映射回原来的 Hit / Chunk；
  - text 由调用方决定。当前项目应传 index_text（文档标题 + 章节 +
    续表表头 + 正文），不要传丢掉了表头上下文的裸 chunk.text。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = ["RerankCandidate", "Reranker"]


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """一个待重排候选；id 在单次请求内必须唯一。"""

    id: str
    text: str


@runtime_checkable
class Reranker(Protocol):
    """重排器：返回 [(candidate_id, 重排分数)]，按重排分数降序。

    重排分数只用于同一次重排内部的先后排序，不与 BM25、向量余弦或
    RRF 分数相加，也不默认设置相关性阈值。
    """

    name: str

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        ...
