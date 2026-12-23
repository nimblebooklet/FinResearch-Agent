"""索引契约 build_index_text 的单元测试。

这三行逻辑决定了 587 个续表块能不能被读懂，必须有测试盯着。
"""

from __future__ import annotations

from rag.indexer.base import build_index_text
from rag.schema import Chunk, make_chunk_id

HEADER = "| 项目 | 2024年 | 2023年 |\n| --- | --- | --- |"


def make_chunk(text: str, *, section: str = "", meta: dict | None = None) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id("d1", 0, text),
        doc_id="d1",
        text=text,
        start=0,
        end=len(text),
        page=1,
        section=section,
        meta=meta or {},
        kind="table" if meta and "table_header" in meta else "text",
    )


def test_order_is_title_section_header_text() -> None:
    chunk = make_chunk("| 45,775 | 36,155 |", section="第二节 > 九、分季度数据",
                       meta={"table_header": HEADER})
    text = build_index_text(chunk, "贵州茅台2024年年度报告")
    lines = text.split("\n")
    assert lines[0] == "贵州茅台2024年年度报告"
    assert lines[1] == "第二节 > 九、分季度数据"
    assert HEADER in text
    assert text.endswith("| 45,775 | 36,155 |")


def test_omits_empty_title_and_section() -> None:
    chunk = make_chunk("正文内容")
    assert build_index_text(chunk, "") == "正文内容"
    assert build_index_text(chunk, "标题") == "标题\n正文内容"


def test_does_not_duplicate_header_when_already_in_text() -> None:
    # 表格第 1 段本来就把表头写进了 text，不能再拼一次
    body = HEADER + "\n| 营业收入 | 170,899 | 147,693 |"
    chunk = make_chunk(body, meta={"table_header": HEADER})
    text = build_index_text(chunk, "茅台")
    assert text.count("| --- | --- | --- |") == 1


def test_continuation_part_gets_header() -> None:
    # 第 2 段只有数据行，必须靠 meta 补表头
    chunk = make_chunk("| 45,775 | 36,155 |", meta={"table_header": HEADER, "table_part": 2})
    text = build_index_text(chunk, "茅台2024")
    assert HEADER in text
    assert text.split("\n")[-1] == "| 45,775 | 36,155 |"
