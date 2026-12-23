"""merge_small（碎片合并）的单元测试：纯内存。"""

from __future__ import annotations

from rag.chunker.base import SplitConfig
from rag.chunker.merge import common_section, merge_small
from rag.schema import Chunk, Document, make_chunk_id

LONG = "甲" * 200
SHORT = "乙" * 40


def build(texts: list[str], sections: list[str]) -> tuple[Document, list[Chunk]]:
    """按行构造 doc 与 chunk，每个 chunk 恰好一行。"""
    doc = Document(doc_id="d1", source="x.pdf", text="\n".join(texts))
    chunks: list[Chunk] = []
    pos = 0
    for text, section in zip(texts, sections):
        chunks.append(Chunk(
            chunk_id=make_chunk_id("d1", pos, text),
            doc_id="d1",
            text=text,
            start=pos,
            end=pos + len(text),
            page=1,
            section=section,
        ))
        pos += len(text) + 1
    return doc, chunks


def test_common_section() -> None:
    assert common_section("第一节 释义", "第一节 释义 > 一、甲") == "第一节 释义"
    assert common_section("第一节 > 一、甲", "第一节 > 二、乙") == "第一节"
    assert common_section("第一节", "第二节") == ""
    assert common_section("", "第一节") == ""


def test_small_chunk_merged_into_previous() -> None:
    doc, chunks = build(
        [LONG, SHORT, LONG],
        ["第一节 > 一、甲", "第一节 > 一、甲", "第一节 > 二、乙"],
    )
    cfg = SplitConfig(min_size=120, max_size=900)
    merged = merge_small(doc, chunks, cfg)

    assert len(merged) == 2
    assert merged[0].text == doc.text[merged[0].start:merged[0].end]
    assert LONG in merged[0].text and SHORT in merged[0].text
    assert merged[1].section == "第一节 > 二、乙"


def test_section_becomes_common_prefix() -> None:
    doc, chunks = build(
        [LONG, SHORT],
        ["第一节 > 一、甲", "第一节 > 二、乙"],
    )
    merged = merge_small(doc, chunks, SplitConfig(min_size=120))
    assert len(merged) == 1
    assert merged[0].section == "第一节"


def test_not_merged_when_not_contiguous() -> None:
    doc = Document(doc_id="d1", source="x.pdf", text=LONG + "\n" + "略过的一行" + "\n" + SHORT)
    chunks = [
        Chunk(make_chunk_id("d1", 0, LONG), "d1", LONG, 0, len(LONG), section="第一节"),
        Chunk(make_chunk_id("d1", len(LONG) + 7, SHORT), "d1", SHORT,
              len(LONG) + 7, len(LONG) + 7 + len(SHORT), section="第一节"),
    ]
    merged = merge_small(doc, chunks, SplitConfig(min_size=120))
    assert len(merged) == 2


def test_not_merged_when_exceeds_max() -> None:
    doc, chunks = build([LONG, SHORT], ["第一节", "第一节"])
    cfg = SplitConfig(min_size=100, target_size=150, max_size=205)  # 200 + 1 + 40 > 205
    assert len(merge_small(doc, chunks, cfg)) == 2


def test_not_merged_without_common_section() -> None:
    doc, chunks = build([LONG, SHORT], ["第一节", "第二节"])
    assert len(merge_small(doc, chunks, SplitConfig(min_size=120))) == 2


def test_ids_unique_after_merge() -> None:
    doc, chunks = build(
        [LONG, SHORT, LONG, SHORT],
        ["第一节 > 一", "第一节 > 二", "第一节 > 三", "第一节 > 四"],
    )
    merged = merge_small(doc, chunks, SplitConfig(min_size=120))
    ids = [c.chunk_id for c in merged]
    assert len(ids) == len(set(ids))
    for chunk in merged:
        assert chunk.text == doc.text[chunk.start:chunk.end]
