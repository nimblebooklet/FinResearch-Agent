"""S0 定长切块：评测对照组。

它不是「最差的方案」，而是「大家默认会写的方案」：按目标长度把行累积成块，
块间保留少量重叠。刻意不识别标题、不处理表格——这些正是 S1/S2 要证明的价值。

它不读 blocks 的字号与坐标，只看文本长度。用它做基线，S1 的提升才有意义。
"""

from __future__ import annotations

from typing import Sequence

from rag.chunker.base import SplitConfig
from rag.schema import Block, Chunk, Document, make_chunk_id

__all__ = ["FixedChunker"]


class FixedChunker:
    """按字符长度硬切，块边界落在行边界上（不切断半句话）。"""

    name = "fixed"

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config or SplitConfig()

    def split(self, doc: Document, blocks: Sequence[Block]) -> list[Chunk]:
        cfg = self.config
        if not blocks:
            return []

        chunks: list[Chunk] = []
        buf: list[Block] = []
        length = 0

        for block in blocks:
            if buf and length + len(block.text) > cfg.target_size:
                chunks.append(self._emit(doc, buf))
                buf = self._overlap_tail(buf, cfg.hard_overlap)
                length = sum(len(b.text) for b in buf)
            buf.append(block)
            length += len(block.text)

        if buf:
            chunks.append(self._emit(doc, buf))
        return chunks

    @staticmethod
    def _overlap_tail(buf: list[Block], overlap: int) -> list[Block]:
        """取末尾若干块作为下一块的开头，总长不超过 overlap。"""
        if overlap <= 0:
            return []
        kept: list[Block] = []
        total = 0
        for block in reversed(buf):
            if total + len(block.text) > overlap:
                break
            kept.append(block)
            total += len(block.text)
        return list(reversed(kept))

    @staticmethod
    def _emit(doc: Document, buf: list[Block]) -> Chunk:
        start = buf[0].start
        end = buf[-1].end
        text = doc.text[start:end]
        return Chunk(
            chunk_id=make_chunk_id(doc.doc_id, start, text),
            doc_id=doc.doc_id,
            text=text,
            start=start,
            end=end,
            page=buf[0].page,
            section="",
        )
