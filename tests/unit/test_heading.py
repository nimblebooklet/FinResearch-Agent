"""heading.py（S1 章节树）的单元测试：合成版面，不碰 PDF。"""

from __future__ import annotations

from typing import Any

from rag.chunker.base import SplitConfig
from rag.chunker.heading import (
    HeadingChunker,
    build_tree,
    detect_body_size,
    heading_level,
    iter_sections,
)
from rag.schema import Block, Document


def make(rows: list[dict[str, Any]]) -> tuple[Document, list[Block]]:
    """rows: [{page, text, size, y, bold?}] -> (doc, blocks)"""
    texts: list[str] = []
    blocks: list[Block] = []
    pos = 0
    for row in rows:
        text = row["text"]
        texts.append(text)
        blocks.append(Block(
            page=row["page"],
            text=text,
            size=row["size"],
            y=row["y"],
            x=0.0,
            bold=row.get("bold", False),
            start=pos,
            end=pos + len(text),
        ))
        pos += len(text) + 1
    return Document(doc_id="d1", source="x.pdf", text="\n".join(texts)), blocks


def test_body_size_is_weighted_by_chars() -> None:
    # 5 个 9pt 短行（共 10 字） vs 1 个 12pt 长行（100 字）-> 正文应是 12pt
    rows = [{"page": 1, "text": "表头", "size": 9.0, "y": 800.0 - i * 10} for i in range(5)]
    rows.append({"page": 1, "text": "正" * 100, "size": 12.0, "y": 700.0})
    _doc, blocks = make(rows)
    assert detect_body_size(blocks) == 12.0


def test_heading_accepted_by_gap() -> None:
    _doc, blocks = make([{"page": 1, "text": "一、一般释义", "size": 10.6, "y": 700.0}])
    assert heading_level(blocks[0], 10.6, gap_ratio=2.5) == 2


def test_heading_rejected_when_gap_normal() -> None:
    _doc, blocks = make([{"page": 1, "text": "一、一般释义", "size": 10.6, "y": 700.0}])
    assert heading_level(blocks[0], 10.6, gap_ratio=1.0) is None


def test_heading_rejected_when_ends_with_period() -> None:
    _doc, blocks = make([{"page": 1, "text": "二、公司全体董事出席董事会会议。", "size": 10.6, "y": 700.0}])
    assert heading_level(blocks[0], 10.6, gap_ratio=3.0) is None


def test_bigger_font_accepted_without_gap() -> None:
    _doc, blocks = make([{"page": 1, "text": "第一节 释义", "size": 14.0, "y": 700.0}])
    assert heading_level(blocks[0], 10.6, gap_ratio=None) == 1


def test_page_top_only_accepts_level_1_or_2() -> None:
    _doc, blocks = make([
        {"page": 1, "text": "一、公司治理相关情况说明", "size": 10.6, "y": 700.0},
        {"page": 1, "text": "1、货币资金", "size": 10.6, "y": 600.0},
    ])
    assert heading_level(blocks[0], 10.6, gap_ratio=None, at_page_top=True) == 2
    assert heading_level(blocks[1], 10.6, gap_ratio=None, at_page_top=True) is None


def test_build_tree_nesting() -> None:
    rows = [
        {"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 1, "text": "正文一", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "正文二", "size": 10.6, "y": 780.0},
        {"page": 1, "text": "正文三", "size": 10.6, "y": 770.0},
        {"page": 1, "text": "一、一般释义", "size": 10.6, "y": 745.0},   # 25 pt 间距
        {"page": 1, "text": "正文四", "size": 10.6, "y": 735.0},
        {"page": 1, "text": "正文五", "size": 10.6, "y": 725.0},
        {"page": 1, "text": "（一）小项", "size": 10.6, "y": 700.0},     # 25 pt 间距
        {"page": 1, "text": "正文六", "size": 10.6, "y": 690.0},
    ]
    _doc, blocks = make(rows)
    root = build_tree(blocks, body_size=10.6)

    assert len(root.children) == 1
    l1 = root.children[0]
    assert l1.title == "第一节 释义"
    assert len(l1.blocks) == 3
    assert len(l1.children) == 1

    l2 = l1.children[0]
    assert l2.title == "一、一般释义"
    assert len(l2.blocks) == 2
    assert len(l2.children) == 1

    l3 = l2.children[0]
    assert l3.title == "（一）小项"
    assert len(l3.blocks) == 1


def test_run_in_heading_stays_as_body() -> None:
    rows = [
        {"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 1, "text": "正文", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "（四）塑强品牌文化势能，赋能战略布局。围绕核心价值观展开。", "size": 10.6, "y": 765.0},
    ]
    _doc, blocks = make(rows)
    root = build_tree(blocks, body_size=10.6)
    l1 = root.children[0]
    assert len(l1.children) == 0
    assert any("塑强品牌" in b.text for b in l1.blocks)


def test_section_paths() -> None:
    rows = [
        {"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 1, "text": "正文", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "一、一般释义", "size": 10.6, "y": 765.0},
    ]
    _doc, blocks = make(rows)
    root = build_tree(blocks, body_size=10.6)
    paths = [path for _section, path in iter_sections(root)]
    assert paths == ["第一节 释义", "第一节 释义 > 一、一般释义"]


def test_preamble_flattened_when_numbers_jump() -> None:
    # 茅台式：重要提示里 一、四 跳号 -> 整个前言不建章节
    rows = [
        {"page": 1, "text": "封面标题", "size": 22.0, "y": 800.0},
        {"page": 1, "text": "声明正文一", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "声明正文二", "size": 10.6, "y": 780.0},
        {"page": 1, "text": "声明正文三", "size": 10.6, "y": 770.0},
        {"page": 1, "text": "一、本公司董事会保证年度报告内容真实", "size": 10.6, "y": 745.0},
        {"page": 1, "text": "声明正文四", "size": 10.6, "y": 735.0},
        {"page": 1, "text": "声明正文五", "size": 10.6, "y": 725.0},
        {"page": 1, "text": "四、公司负责人声明", "size": 10.6, "y": 700.0},
        {"page": 1, "text": "声明正文六", "size": 10.6, "y": 690.0},
        {"page": 2, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 2, "text": "正文", "size": 10.6, "y": 790.0},
    ]
    _doc, blocks = make(rows)
    root = build_tree(blocks, body_size=10.6)

    assert len(root.children) == 1
    assert root.children[0].title == "第一节 释义"
    texts = [b.text for b in root.blocks]
    assert "一、本公司董事会保证年度报告内容真实" in texts
    assert "四、公司负责人声明" in texts


def test_preamble_kept_when_numbers_consecutive() -> None:
    # 中芯式：重大事项提示 一、二、三 连续 -> 保留为独立小节
    rows = [
        {"page": 1, "text": "一、风险提示甲", "size": 10.6, "y": 800.0},
        {"page": 1, "text": "正文一", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "正文二", "size": 10.6, "y": 780.0},
        {"page": 1, "text": "二、风险提示乙", "size": 10.6, "y": 755.0},
        {"page": 1, "text": "正文三", "size": 10.6, "y": 745.0},
        {"page": 1, "text": "正文四", "size": 10.6, "y": 735.0},
        {"page": 1, "text": "三、风险提示丙", "size": 10.6, "y": 710.0},
        {"page": 1, "text": "正文五", "size": 10.6, "y": 700.0},
        {"page": 2, "text": "第一节 释义", "size": 14.0, "y": 800.0},
    ]
    _doc, blocks = make(rows)
    root = build_tree(blocks, body_size=10.6)

    titles = [s.title for s in root.children]
    assert titles == ["一、风险提示甲", "二、风险提示乙", "三、风险提示丙", "第一节 释义"]


def test_document_without_level1_keeps_sections() -> None:
    rows = [
        {"page": 1, "text": "一、甲", "size": 10.6, "y": 800.0},
        {"page": 1, "text": "正文一", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "正文二", "size": 10.6, "y": 780.0},
        {"page": 1, "text": "二、乙", "size": 10.6, "y": 755.0},
        {"page": 1, "text": "正文三", "size": 10.6, "y": 745.0},
        {"page": 1, "text": "正文四", "size": 10.6, "y": 735.0},
        {"page": 1, "text": "三、丙", "size": 10.6, "y": 710.0},
        {"page": 1, "text": "正文五", "size": 10.6, "y": 700.0},
    ]
    _doc, blocks = make(rows)
    root = build_tree(blocks, body_size=10.6)
    assert [s.title for s in root.children] == ["一、甲", "二、乙", "三、丙"]


def test_heading_chunker_labels_preamble() -> None:
    rows = [
        {"page": 1, "text": "封面标题", "size": 22.0, "y": 800.0},
        {"page": 1, "text": "第一段正文", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "第二段正文", "size": 10.6, "y": 780.0},
        {"page": 2, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 2, "text": "正文一段", "size": 10.6, "y": 790.0},
    ]
    doc, blocks = make(rows)
    chunks = HeadingChunker().split(doc, blocks)

    assert chunks[0].section == "前言"
    assert "封面标题" in chunks[0].text
    assert chunks[1].section == "第一节 释义"


def test_heading_chunker_uses_full_path() -> None:
    rows = [
        {"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 1, "text": "正文一", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "正文二", "size": 10.6, "y": 780.0},
        {"page": 1, "text": "正文三", "size": 10.6, "y": 770.0},
        {"page": 1, "text": "一、一般释义", "size": 10.6, "y": 745.0},
        {"page": 1, "text": "正文四", "size": 10.6, "y": 735.0},
    ]
    doc, blocks = make(rows)
    # min_size=1：关闭碎片合并，单独验证章节结构
    chunks = HeadingChunker(SplitConfig(min_size=1)).split(doc, blocks)
    paths = [c.section for c in chunks]
    assert "第一节 释义" in paths
    assert "第一节 释义 > 一、一般释义" in paths


def test_heading_chunker_drops_toc_lines() -> None:
    rows = [
        {"page": 1, "text": "第一节 释义..............4", "size": 12.0, "y": 800.0},
        {"page": 1, "text": "第二节 概览..............9", "size": 12.0, "y": 790.0},
        {"page": 2, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 2, "text": "正文", "size": 10.6, "y": 790.0},
    ]
    doc, blocks = make(rows)
    chunks = HeadingChunker().split(doc, blocks)
    joined = "\n".join(c.text for c in chunks)
    assert "........" not in joined


def test_heading_chunker_splits_long_section() -> None:
    rows = [{"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0}]
    for i in range(30):
        rows.append({"page": 2, "text": "正" * 50, "size": 10.6, "y": 780.0 - i * 10})
    doc, blocks = make(rows)
    cfg = SplitConfig(target_size=500, min_size=1)
    chunks = HeadingChunker(cfg).split(doc, blocks)

    body_chunks = [c for c in chunks if c.section == "第一节 释义"]
    assert len(body_chunks) >= 2
    for chunk in body_chunks:
        # 无标点的长行会一路撑到 max_size 才硬断
        assert len(chunk.text) <= cfg.max_size + 60
        assert chunk.text == doc.text[chunk.start:chunk.end]


def test_chunks_end_at_sentence_boundary() -> None:
    rows = [{"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0}]
    y = 780.0
    for i in range(30):
        text = "甲" * 44 + ("。" if i % 3 == 2 else "乙")
        rows.append({"page": 1, "text": text, "size": 10.6, "y": y})
        y -= 10.0
    doc, blocks = make(rows)

    cfg = SplitConfig(target_size=300, min_size=1)
    chunks = HeadingChunker(cfg).split(doc, blocks)

    assert len(chunks) > 2
    for chunk in chunks[:-1]:  # 最后一块可能是自然结束，不强制
        assert chunk.text.rstrip().endswith(("。", "！", "？", "；")), chunk.text[-20:]


def test_heading_chunker_ids_unique() -> None:
    rows = [
        {"page": 1, "text": "第一节 释义", "size": 14.0, "y": 800.0},
        {"page": 1, "text": "正文一", "size": 10.6, "y": 790.0},
        {"page": 1, "text": "一、甲", "size": 10.6, "y": 765.0},
        {"page": 1, "text": "正文二", "size": 10.6, "y": 755.0},
    ]
    doc, blocks = make(rows)
    chunks = HeadingChunker().split(doc, blocks)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_dropped_toc_does_not_leak_into_chunks() -> None:
    # 目录行被丢弃后，前后两块在 doc.text 里不连续；切块必须在断点处断开，
    # 否则会把被删掉的目录文字一起包进 chunk
    texts = ["正" * 40, "文" * 40, "目录行..............1", "后" * 40]
    doc_text = "\n".join(texts)
    doc = Document(doc_id="d1", source="x.pdf", text=doc_text)

    blocks: list[Block] = []
    pos = 0
    for text in texts:
        blocks.append(Block(page=1, text=text, size=10.6, y=800.0 - pos, x=0.0,
                            start=pos, end=pos + len(text)))
        pos += len(text) + 1

    chunks = HeadingChunker().split(doc, blocks)
    joined = "".join(c.text for c in chunks)
    assert "........" not in joined
    assert len(chunks) == 2
    for chunk in chunks:
        assert chunk.text == doc.text[chunk.start:chunk.end]


def test_table_block_is_atomic_chunk() -> None:
    markdown = "| 科目 | 2024年 |\n| --- | --- |\n| 营业收入 | 170,899 |"
    texts = ["第一节 释义", "正文一", markdown, "正文二"]
    doc = Document(doc_id="d1", source="x.pdf", text="\n".join(texts))

    blocks: list[Block] = []
    pos = 0
    for i, text in enumerate(texts):
        blocks.append(Block(
            page=1, text=text, size=14.0 if i == 0 else 10.6, y=800.0 - i * 20,
            x=0.0, start=pos, end=pos + len(text),
            kind="table" if i == 2 else "text",
        ))
        pos += len(text) + 1

    chunks = HeadingChunker(SplitConfig(min_size=1)).split(doc, blocks)
    table_chunks = [c for c in chunks if c.kind == "table"]

    assert len(table_chunks) == 1
    assert table_chunks[0].text == markdown
    # 正文块里不能混进表格 markdown
    for chunk in chunks:
        if chunk.kind != "table":
            assert "| --- |" not in chunk.text


def test_table_does_not_become_heading() -> None:
    _doc, blocks = make([
        {"page": 1, "text": "| 一、什么 | 值 |\n| --- | --- |\n| a | 1 |", "size": 0.0, "y": 700.0},
    ])
    table_block = Block(page=1, text=blocks[0].text, size=0.0, y=700.0, x=0.0,
                        start=blocks[0].start, end=blocks[0].end, kind="table")
    assert heading_level(table_block, 10.6, gap_ratio=5.0) is None


def test_detect_body_size_ignores_tables() -> None:
    rows = [{"page": 1, "text": "正" * 100, "size": 10.6, "y": 800.0}]
    _doc, blocks = make(rows)
    table = Block(page=1, text="| a | b |\n| --- | --- |\n| 1 | 2 |", size=0.0,
                  y=700.0, x=0.0, start=blocks[-1].end + 1, end=blocks[-1].end + 40,
                  kind="table")
    assert detect_body_size([*blocks, table]) == 10.6


def test_toc_dot_leader_is_not_heading() -> None:
    _doc, blocks = make([
        {"page": 3, "text": "第一节 释义................................", "size": 12.0, "y": 700.0},
        {"page": 3, "text": "一、一般释义…………", "size": 12.0, "y": 600.0},
    ])
    assert heading_level(blocks[0], 10.6, gap_ratio=3.0) is None
    assert heading_level(blocks[1], 10.6, gap_ratio=3.0) is None


def test_config_gap_ratio_validation() -> None:
    import pytest

    with pytest.raises(ValueError):
        SplitConfig(heading_gap_ratio=1.0)
