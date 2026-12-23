"""FixedChunker（S0 基线）的单元测试：纯内存，不碰 PDF。"""

from __future__ import annotations

import pytest

from rag.chunker.base import SplitConfig
from rag.chunker.fixed import FixedChunker
from rag.schema import Block, Document


def make_doc(n_lines: int = 20, line_len: int = 50, page_every: int = 10) -> tuple[Document, list[Block]]:
    """造一篇合成文档：每行 3 + line_len 个字符，行间以换行分隔。"""
    lines = [f"L{i:02d}" + "字" * line_len for i in range(n_lines)]
    blocks: list[Block] = []
    pos = 0
    for i, line in enumerate(lines):
        blocks.append(Block(
            page=i // page_every + 1,
            text=line,
            size=10.6,
            y=0.0,
            x=0.0,
            start=pos,
            end=pos + len(line),
        ))
        pos += len(line) + 1
    doc = Document(doc_id="d1", source="x.pdf", text="\n".join(lines))
    return doc, blocks


def test_empty_blocks_returns_empty() -> None:
    doc = Document(doc_id="d1", source="x.pdf", text="")
    assert FixedChunker().split(doc, []) == []


def test_short_doc_single_chunk() -> None:
    doc, blocks = make_doc(n_lines=3, line_len=20)
    chunks = FixedChunker().split(doc, blocks)
    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].end == len(doc.text)


def test_slice_invariant_holds() -> None:
    doc, blocks = make_doc()
    for chunk in FixedChunker().split(doc, blocks):
        assert chunk.text == doc.text[chunk.start:chunk.end]


def test_chunk_ids_unique() -> None:
    doc, blocks = make_doc()
    chunks = FixedChunker().split(doc, blocks)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_no_gap_between_chunks() -> None:
    doc, blocks = make_doc()
    chunks = FixedChunker().split(doc, blocks)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(doc.text)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start <= prev.end  # 有重叠或首尾相接，不允许出现空洞


def test_overlap_exists() -> None:
    doc, blocks = make_doc()
    chunks = FixedChunker().split(doc, blocks)
    assert any(nxt.start < prev.end for prev, nxt in zip(chunks, chunks[1:]))


def test_sizes_near_target() -> None:
    doc, blocks = make_doc(n_lines=30, line_len=50)
    cfg = SplitConfig(target_size=300, hard_overlap=60)
    chunks = FixedChunker(cfg).split(doc, blocks)
    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert 250 <= len(chunk.text) <= 300 + 53  # 不超过目标 + 单行上限


def test_page_is_first_block_page() -> None:
    doc, blocks = make_doc(n_lines=20, line_len=50, page_every=5)
    page_by_start = {b.start: b.page for b in blocks}
    for chunk in FixedChunker().split(doc, blocks):
        # 块总是从一个 block 的起点开始，因此页号必然等于该 block 的页号
        assert chunk.page == page_by_start[chunk.start]


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        SplitConfig(min_size=600, target_size=500)
    with pytest.raises(ValueError):
        SplitConfig(target_size=500, max_size=400)
    with pytest.raises(ValueError):
        SplitConfig(hard_overlap=500, target_size=500)
