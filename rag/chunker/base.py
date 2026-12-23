"""Chunker 接口与切分参数。

为什么配置集中在这里：
  S0（定长）与 S1（结构）必须共用同一套尺寸参数，否则评测里「块变大了」
  和「策略变好了」两个变量混在一起，分数没法解释。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path  # noqa: F401  # 供实现方类型标注使用
from typing import Protocol, Sequence, runtime_checkable

from rag.schema import Block, Chunk, Document

__all__ = ["SplitConfig", "Chunker"]


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """切块尺寸参数（单位：字符，不是 token）。

    中文场景下 1 字符 ≈ 0.6~0.7 token（BGE 分词器），
    target_size=500 约等于 320 token，安全落在 512 的模型上限内。
    """

    target_size: int = 500    # 目标块大小
    min_size: int = 120       # 小于此值视为碎片
    max_size: int = 900       # 大于此值必须二次切分
    hard_overlap: int = 60    # 硬切时的重叠字符数
    title_ratio: float = 1.15  # 标题字号阈值 = 正文字号 × 该系数
    heading_max_len: int = 60  # 超过此长度的行不当作标题
    heading_gap_ratio: float = 1.4  # 行距比阈值：标题上方留白 / 页内中位行距

    def __post_init__(self) -> None:
        if not 0 < self.min_size < self.target_size < self.max_size:
            raise ValueError(
                "尺寸必须满足 0 < min_size < target_size < max_size，"
                f"当前 {self.min_size}/{self.target_size}/{self.max_size}"
            )
        if not 0 <= self.hard_overlap < self.target_size:
            raise ValueError(f"hard_overlap 必须小于 target_size，当前 {self.hard_overlap}")
        if self.heading_gap_ratio <= 1.0:
            raise ValueError(f"heading_gap_ratio 必须大于 1，当前 {self.heading_gap_ratio}")


@runtime_checkable
class Chunker(Protocol):
    """所有切块策略的统一入口。"""

    name: str

    def split(self, doc: Document, blocks: Sequence[Block]) -> list[Chunk]:
        """把一篇文档切成若干 Chunk。

        契约：每个返回的 chunk 必须满足 chunk.text == doc.text[chunk.start:chunk.end]，
        且 chunk.chunk_id 由 make_chunk_id 生成。
        """
        ...
