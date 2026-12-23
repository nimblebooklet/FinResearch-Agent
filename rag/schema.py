"""纯数据契约层：Document / Block / Chunk / Hit 的唯一形状定义。

设计依据（方案卡 #01 / #03）：
  1. 本模块是整棵依赖树的叶子：只 import 标准库，不 import 项目内任何模块。
  2. chunk_id 全项目只由 make_chunk_id 生成，别处不得自行拼接。
  3. 强 invariant：chunk.text == document.text[chunk.start:chunk.end]（允许首尾空白差异）
     —— 因此文本规范化只在 parser 里做一次，chunker 之后不得再改动字符。
  4. Block 是 parser 的输出、chunker 的输入；它的 start/end 同样指向 document.text，
     保证 chunker 能在不改字符的前提下按版面切分。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Document", "Block", "Chunk", "Hit", "make_chunk_id"]

# chunk_id 中内容指纹的十六进制长度（6 位 = 24 bit，冲突概率对本场景足够低）
_HASH_LEN = 6


@dataclass(frozen=True, slots=True)
class Document:
    """一篇已解析、已规范化的原文；所有偏移量以它的 text 为基准。"""

    doc_id: str
    source: str
    text: str
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Block:
    """解析出的一行文字，带版面信息。

    PDF 里没有「标题」这个概念，只有「某坐标、某字号、某段文字」。
    判断标题是 chunker 的职责，parser 只负责忠实还原版面。

    kind：
      - "text"  —— 普通行，text 是一行文字；
      - "table" —— 整张表格，text 是 markdown 表格（可能含换行），
                   字号记 0，不参与正文字号统计与标题判定。
    """

    page: int
    text: str
    size: float
    y: float
    x: float
    bold: bool = False
    start: int = 0
    end: int = 0
    kind: str = "text"
    # 版面高度（pt）：文字行为 0，表格块为整表高度。
    # 算「上一行到本行」的间距时要用「上一块的底边」，表格没有它就会把
    # 表格后面的标题误判成普通正文。
    height: float = 0.0


@dataclass(frozen=True, slots=True)
class Chunk:
    """Document 的一个连续切片，是检索、引用、去重的最小单位。

    注意：meta 是 dict，因此实例不可哈希；需要按 id 索引时请用 chunk_id。
    """

    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    page: int = 0
    section: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    kind: str = "text"


@dataclass(frozen=True, slots=True)
class Hit:
    """一次检索命中：命中的 chunk、相关度分数、以及是哪一路召回它的。"""

    chunk: Chunk
    score: float
    source: str = ""  # "bm25" | "dense" | "hybrid"


def make_chunk_id(doc_id: str, start: int, text: str) -> str:
    """全项目唯一的 chunk_id 生成规则。

    同一文档、同一位置、同一内容 -> 同一 id（重复建库不产生重复条目）；
    切块策略变化导致内容或位置变化 -> id 变化（旧索引可被识别为过期）。

    Args:
        doc_id: 所属文档 id。
        start: 该块在 Document.text 中的起始字符偏移。
        text: 该块正文，用于生成内容指纹。

    Returns:
        形如 ``"d1#000123-9f2c1a"`` 的字符串。
    """
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:_HASH_LEN]
    return f"{doc_id}#{start:06d}-{digest}"
