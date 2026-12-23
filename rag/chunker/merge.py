"""切块后的尺寸归一化：把碎片并进相邻块（M2.5 第一步）。

碎片（< min_size）有两个坏处：白占 top_k 名额，且单独成块时信息量不足
（「十二、其他」这种只有一行的节，向量里没有任何可用特征）。

合并必须同时满足四条：
  1. 两块在原文中连续（block.start == prev.end + 1）——否则并完就破坏切片 invariant；
  2. 后一块本身是碎片（< min_size）；
  3. 合并后不超过 max_size；
  4. 两块有公共章节前缀——不做跨章合并，「第一节的内容 + 第二节的内容」没有检索意义。

合并后的 section 取公共前缀：「第一节 > 一、甲」+「第一节 > 二、乙」->「第一节」。
"""

from __future__ import annotations

from typing import Sequence

from rag.chunker.base import SplitConfig
from rag.schema import Chunk, Document, make_chunk_id

__all__ = ["merge_small", "common_section"]


def common_section(a: str, b: str) -> str:
    """两个章节路径的公共前缀，用「 > 」分隔。"""
    if not a or not b:
        return ""
    parts_a = a.split(" > ")
    parts_b = b.split(" > ")
    common: list[str] = []
    for left, right in zip(parts_a, parts_b):
        if left != right:
            break
        common.append(left)
    return " > ".join(common)


def _is_caption(text: str) -> bool:
    """判断一行文字是不是表格的「表题 / 单位」这类说明。

    真表题很短、不带句号；而「（一）募集资金投资项目的风险 + 整段正文」这种
    是独立的小节内容，不该被吸进表格里。
    """
    stripped = text.rstrip()
    if stripped.endswith(("。", "！", "？")):
        return False
    return len(stripped.splitlines()) <= 2


def merge_small(
    doc: Document,
    chunks: Sequence[Chunk],
    config: SplitConfig | None = None,
) -> list[Chunk]:
    """把碎片并进前一块；无法合并的保持原样。"""
    config = config or SplitConfig()
    if not chunks:
        return []

    out: list[Chunk] = [chunks[0]]
    for chunk in chunks[1:]:
        prev = out[-1]
        contiguous = chunk.start == prev.end + 1
        combined = len(prev.text) + len(chunk.text) + 1

        if not contiguous or combined > config.max_size:
            out.append(chunk)
            continue

        # 表格把正文切成了许多「表题 / 单位 / 注释」小行。
        # 这些行本来就属于相邻的表格，并进去比留成碎片有价值得多。
        caption = (
            chunk.kind == "table"
            and prev.kind == "text"
            and len(prev.text) < config.min_size
            and _is_caption(prev.text)
        )
        footnote = prev.kind == "table" and chunk.kind == "text" and len(chunk.text) < config.min_size
        if caption or footnote:
            start, end = prev.start, chunk.end
            text = doc.text[start:end]
            keeper = chunk if caption else prev
            out[-1] = Chunk(
                chunk_id=make_chunk_id(doc.doc_id, start, text),
                doc_id=doc.doc_id,
                text=text,
                start=start,
                end=end,
                page=prev.page,
                section=keeper.section,
                meta=keeper.meta,
                kind="table",
            )
            continue

        mergeable = (
            chunk.kind == "text"
            and prev.kind == "text"  # 表格块不与正文合并，否则 markdown 会被粘进段落
            and len(chunk.text) < config.min_size
        )
        section = common_section(prev.section, chunk.section) if mergeable else ""
        if not mergeable or not section:
            out.append(chunk)
            continue

        start, end = prev.start, chunk.end
        text = doc.text[start:end]
        out[-1] = Chunk(
            chunk_id=make_chunk_id(doc.doc_id, start, text),
            doc_id=doc.doc_id,
            text=text,
            start=start,
            end=end,
            page=prev.page,
            section=section,
        )

    return out
