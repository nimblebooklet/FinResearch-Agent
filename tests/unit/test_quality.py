"""quality.py（切块自动检查）的单元测试。"""

from __future__ import annotations

from rag.quality import check_chunks, coverage_ratio, uncovered_spans
from rag.schema import Block, Chunk, Document, make_chunk_id


def make_doc(text: str) -> Document:
    return Document(doc_id="d1", source="x.pdf", text=text)


def make_chunk(doc: Document, start: int, end: int, *, section: str = "第一节", kind: str = "text") -> Chunk:
    text = doc.text[start:end]
    return Chunk(
        chunk_id=make_chunk_id(doc.doc_id, start, text),
        doc_id=doc.doc_id,
        text=text,
        start=start,
        end=end,
        page=1,
        section=section,
        kind=kind,
    )


def test_clean_chunks_have_no_issues() -> None:
    doc = make_doc("第一节 释义\n正文内容一。\n正文内容二。")
    chunks = [make_chunk(doc, 0, len(doc.text))]
    assert check_chunks(doc, chunks) == []


def test_detects_mid_sentence_start() -> None:
    doc = make_doc("，从这里开始。")
    issues = check_chunks(doc, [make_chunk(doc, 0, len(doc.text))])
    assert [i.code for i in issues] == ["cut_start"]


def test_detects_table_without_header() -> None:
    doc = make_doc("| a | b |\n| --- | --- |\n| 1 | 2 |")
    issues = check_chunks(doc, [make_chunk(doc, 0, len(doc.text), kind="table")])
    assert issues == []  # 正常表格不该报

    doc2 = make_doc("a b\n--- ---\n1 2")
    issues2 = check_chunks(doc2, [make_chunk(doc2, 0, len(doc2.text), kind="table")])
    assert "table_no_header" in {i.code for i in issues2}


def test_detects_table_leak_into_text() -> None:
    doc = make_doc("正文\n| --- |\n更多正文")
    issues = check_chunks(doc, [make_chunk(doc, 0, len(doc.text))])
    assert "table_leak" in {i.code for i in issues}


def test_detects_table_without_section() -> None:
    doc = make_doc("| a | b |\n| --- | --- |\n| 1 | 2 |")
    issues = check_chunks(doc, [make_chunk(doc, 0, len(doc.text), section="", kind="table")])
    assert "table_no_section" in {i.code for i in issues}


def test_detects_duplicate_chunks() -> None:
    doc = make_doc("甲" * 50)
    chunk = make_chunk(doc, 0, 50)
    issues = check_chunks(doc, [chunk, chunk])
    assert "duplicate" in {i.code for i in issues}


def test_uncovered_spans_and_ratio() -> None:
    doc = make_doc("A" * 100 + "B" * 400 + "C" * 100)
    chunks = [make_chunk(doc, 0, 100), make_chunk(doc, 500, 600)]
    spans = uncovered_spans(doc, chunks)
    assert spans == [(100, 500)]
    assert coverage_ratio(doc, chunks) == 200 / 600


def test_big_gap_is_reported() -> None:
    doc = make_doc("A" * 100 + "漏" * 400 + "C" * 100)
    chunks = [make_chunk(doc, 0, 100), make_chunk(doc, 500, 600)]
    issues = check_chunks(doc, chunks)
    assert "gap" in {i.code for i in issues}
