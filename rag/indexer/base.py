"""索引层的契约：把一个 Chunk 变成「可检索的文本」。

这是切块层留给索引层的唯一约定，也是整个项目最容易被忽略、又最影响效果的三行：
续表块的表头存在 meta 里、年份存在 section 里，不拼回去，模型看到的就是
「一堆没有标签的数字」。

顺序：文档标题 -> 章节路径 -> 表格表头 -> 正文
  标题给「这是哪家公司哪一年」，
  章节给「这是哪一节」，
  表头给「这几列是什么」，
  最后才是证据本身。
"""

from __future__ import annotations

from typing import Protocol, Sequence

from rag.schema import Chunk, Document

__all__ = ["build_index_text", "Indexer"]


def build_index_text(chunk: Chunk, doc_title: str) -> str:
    """拼出送进索引的文本。绝不修改 chunk.text 本身。"""
    parts: list[str] = []
    if doc_title:
        parts.append(doc_title)
    if chunk.section:
        parts.append(chunk.section)

    header = chunk.meta.get("table_header")
    # 续表块的表头只在 meta 里；第 1 段本来就有表头，别重复拼
    if header and header not in chunk.text:
        parts.append(str(header))

    parts.append(chunk.text)
    return "\n".join(parts)


class Indexer(Protocol):
    """把一批文档建成索引。实现方：build.py（后续还有 vector 版本）。"""

    def build(self, documents: Sequence[tuple[Document, Sequence[Chunk]]]) -> None:
        ...
