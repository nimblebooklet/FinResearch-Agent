"""跨页续表的单位证据：只在严格可确认的连续关系下回溯。"""

import json
from pathlib import Path

import pytest

from rag.compressor import CompressionConfig, ExtractiveCompressor
from rag.retriever import load_chunks
from rag.schema import Hit

ROOT = Path(__file__).resolve().parents[3]
INDEX_DIR = ROOT / "data" / "index"
HEADER = "| 项目 | 2024年 | 2025年 |\n| --- | --- | --- |"
TABLE = HEADER + "\n| 存货 | 30 | 40 |"
_SMIC_REQUIRED_CHUNKS = {
    "8312f007e5#331890-1a6f3a",
    "8312f007e5#332508-ee73fa",
    "8312f007e5#349120-b90365",
    "8312f007e5#349770-998191",
}


def _has_smic_index() -> bool:
    """只有真正的两份财报索引才运行该回归；Web 上传产生的其它索引不算。"""
    path = INDEX_DIR / "chunks.jsonl"
    if not path.is_file():
        return False
    try:
        ids = {
            json.loads(line)["chunk_id"]
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    except (OSError, KeyError, ValueError):
        return False
    return _SMIC_REQUIRED_CHUNKS <= ids


def _line(cells):
    return "| " + " | ".join(cells) + " |"


def _unit_span(ev):
    return next(s for s in ev.spans if s.text.strip() == "单位：万元")


def test_reset_table_part_continuation_recovers_traceable_unit(corpus):
    prefix = corpus.add(
        "上一节说明\n十二、资产质量分析\n单位：万元", page=10, section="十一、经营成果分析"
    )
    first = corpus.add(
        HEADER + "\n| 货币资金 | 10 | 20 |", page=10, section="十二、资产质量分析"
    )
    target = corpus.add(
        TABLE, page=11, section="十二、资产质量分析",
        meta={"table_header": HEADER, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" in evidence.text and "| 存货 | 30 | 40 |" in evidence.text
    assert evidence.metadata_header == ""
    span = _unit_span(evidence)
    assert span.chunk_id == prefix.chunk.chunk_id and span.page == 10
    assert {s.chunk_id for s in evidence.spans} >= {
        prefix.chunk.chunk_id, target.chunk.chunk_id
    }
    # 上一页表格只作为条件证明与单位锚点，不重复拼接其表头，保证当前表仍可裁剪。
    assert evidence.text.count("| 项目 | 2024年 | 2025年 |") == 1
    # 回溯仍由 context_lookback 控制；结构合并本身不把更早单位绕过配置带进来。
    no_lookback = ExtractiveCompressor(
        corpus.items, config=CompressionConfig(context_lookback=0)
    ).compress("存货", [target]).context_text
    assert "单位：万元" not in no_lookback


def test_previous_page_trailing_blank_columns_do_not_block_unit(corpus):
    prev_main = _line(["项目", "2024年", "", "2025年", "", ""])
    cur_main = _line(["项目", "2024年", "", "", "2025年", "", ""])
    prev_sub = _line(["", "金额", "占比", "金额", "占比", ""])
    cur_sub = _line(["", "金额", "", "占比", "金额", "占比", ""])
    prev_sep = _line(["---"] * 6)
    cur_sep = _line(["---"] * 7)
    prev_text = "\n".join([
        prev_main, prev_sep, prev_sub,
        _line(["短期借款", "10", "1%", "20", "2%", ""]),
    ])
    cur_header = cur_main + "\n" + cur_sep
    cur_text = "\n".join([
        cur_header, cur_sub,
        _line(["合同负债", "30", "3%", "40", "4%", "", ""]),
    ])
    corpus.add("十三、偿债能力分析\n单位：万元", page=20, section="十三、偿债能力分析")
    corpus.add(prev_text, page=20, section="十三、偿债能力分析")
    target = corpus.add(
        cur_text, page=21, section="十三、偿债能力分析",
        meta={"table_header": cur_header, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("合同负债", [target]).evidences
    assert "单位：万元" in evidence.text
    assert "| 合同负债 | 30 | 3% | 40 | 4% |  |  |" in evidence.text
    assert evidence.metadata_header == ""
    assert _unit_span(evidence).page == 20


def _boundary_corpus(corpus, *, gap=1, same_section=True, trailing_note=False,
                     prev_part_meta=False, different_header=False):
    header = HEADER
    prev_header = header.replace("2025年", "2023年") if different_header else header
    prev_text = prev_header + "\n| 货币资金 | 10 | 20 |"
    if trailing_note:
        prev_text += "\n注：该表为旧表，以下开始新表。"
    prev_meta = (
        {"table_header": prev_header, "table_part": 1, "table_parts": 2}
        if prev_part_meta else None
    )
    corpus.add("十二、资产质量分析\n单位：万元", page=30, section="十二、资产质量分析")
    corpus.add(
        prev_text, page=30,
        section="十二、资产质量分析" if same_section else "十一、其他节",
        meta=prev_meta,
    )
    return corpus.add(
        TABLE, page=30 + gap,
        section="十二、资产质量分析",
        meta={"table_header": header, "table_part": 1, "table_parts": 2},
    )


@pytest.mark.parametrize("kwargs", [
    {"gap": 2},
    {"same_section": False},
    {"trailing_note": True},
    {"prev_part_meta": True},
    {"different_header": True},
])
def test_do_not_inherit_unit_without_strict_continuity(corpus, kwargs):
    target = _boundary_corpus(corpus, **kwargs)
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text
    assert "| 存货 | 30 | 40 |" in evidence.text


def test_local_unit_row_blocks_inheritance_and_is_preserved(corpus):
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(
        HEADER + "\n| 货币资金 | 10 | 20 |", page=40, section="财报"
    )
    target = corpus.add(
        HEADER + "\n| 单位：元 | | |\n| 存货 | 30 | 40 |",
        page=41, section="财报",
        meta={"table_header": HEADER, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：元" in evidence.text
    assert "单位：万元" not in evidence.text
    assert "| 单位：元 | | |" in evidence.text
    assert "| 存货 | 30 | 40 |" in evidence.text


def test_current_page_new_title_row_blocks_inheritance(corpus):
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(HEADER + "\n| 货币资金 | 10 | 20 |", page=40, section="财报")
    target = corpus.add(
        HEADER + "\n| 母公司资产负债表 | | |\n| 存货 | 30 | 40 |",
        page=41, section="财报",
        meta={"table_header": HEADER, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text
    assert "| 存货 | 30 | 40 |" in evidence.text


def test_pipe_note_as_previous_tail_is_not_a_data_row(corpus):
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(
        HEADER + "\n| 货币资金 | 10 | 20 |\n| 注：本表完，下表为母公司 | | |",
        page=40, section="财报",
    )
    target = corpus.add(
        TABLE, page=41, section="财报",
        meta={"table_header": HEADER, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text


def test_blank_header_column_with_data_cannot_disguise_as_placeholder(corpus):
    wide_header = "| 项目 | 2024年 | 2025年 |  |\n| --- | --- | --- | --- |"
    wide_table = wide_header + "\n| 存货 | 30 | 40 | 777 |"
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(HEADER + "\n| 货币资金 | 10 | 20 |", page=40, section="财报")
    target = corpus.add(
        wide_table, page=41, section="财报",
        meta={"table_header": wide_header, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text
    assert "777" in evidence.text


def _multi_level_table(*, mutate_leaf: bool = False) -> tuple[str, str]:
    main = "|  | 2019年度 |  | 2018年度 |  |"
    sep = "| --- | --- | --- | --- | --- |"
    group = "| 项目 |  |  |  |  |"
    leaf = "|  | 金额 | 比例 | 金额 | 比例 |"
    if mutate_leaf:
        leaf = "|  | 金额 | 股数 | 金额 | 比例 |"
    data = "| 职工薪酬 | 60,350 | 39.76% | 48,564 | 41.89% |"
    return "\n".join([main, sep, group, leaf, data]), main + "\n" + sep


def test_multilevel_leaf_header_mutation_blocks_inheritance(corpus):
    previous_text, _ = _multi_level_table()
    mutated_text, mutated_header = _multi_level_table(mutate_leaf=True)
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(previous_text, page=40, section="财报")
    target = corpus.add(
        mutated_text, page=41, section="财报",
        meta={"table_header": mutated_header, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("职工薪酬", [target]).evidences
    assert "单位：万元" not in evidence.text


def test_multilevel_header_continuation_without_mutation_still_inherits(corpus):
    table_text, header = _multi_level_table()
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(table_text, page=40, section="财报")
    target = corpus.add(
        table_text, page=41, section="财报",
        meta={"table_header": header, "table_part": 1, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("职工薪酬", [target]).evidences
    assert "单位：万元" in evidence.text
    assert "| 职工薪酬 | 60,350 | 39.76% | 48,564 | 41.89% |" in evidence.text


def _metadata_continuation(corpus, second_text):
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(
        HEADER + "\n| 货币资金 | 10 | 20 |", page=40, section="财报",
        meta={"table_header": HEADER, "table_part": 1, "table_parts": 2},
    )
    return corpus.add(
        second_text, page=41, section="财报",
        meta={"table_header": HEADER, "table_part": 2, "table_parts": 2},
    )


def test_later_continuation_part_with_new_title_cannot_inherit_unit(corpus):
    target = _metadata_continuation(
        corpus, "| 2025年母公司资产负债表 | | |\n| 存货 | 30 | 40 |"
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text
    assert "| 存货 | 30 | 40 |" in evidence.text


def test_later_continuation_part_with_changed_header_cannot_inherit_unit(corpus):
    target = _metadata_continuation(
        corpus, "| 项目 | 2022年 | 2023年 |\n| 存货 | 30 | 40 |"
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text


def test_normal_later_continuation_part_still_inherits_unit(corpus):
    target = _metadata_continuation(corpus, "| 存货 | 30 | 40 |")
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" in evidence.text
    assert "| 存货 | 30 | 40 |" in evidence.text


@pytest.mark.parametrize("second_text,keep_unit", [
    ("| 母公司资产负债表（单位：元） | | |\n| 存货 | 30 | 40 |", "单位：元"),
    ("| 2025年母公司资产负债表： | | |\n| 存货 | 30 | 40 |", None),
    ("| 未知文字 | | |\n| 存货 | 30 | 40 |", None),
])
def test_cross_page_later_part_cannot_hide_unknown_or_unit_bearing_title(
    corpus, second_text, keep_unit
):
    target = _metadata_continuation(corpus, second_text)
    evidence, = ExtractiveCompressor(corpus.items).compress("存货", [target]).evidences
    assert "单位：万元" not in evidence.text
    if keep_unit is not None:
        assert keep_unit in evidence.text
        assert "| 母公司资产负债表（单位：元） | | |" in evidence.text
    assert "| 存货 | 30 | 40 |" in evidence.text


def test_same_page_empty_amount_rows_still_allow_unit(corpus):
    corpus.add("单位：万元", page=40, section="财报")
    corpus.add(
        "| 项目 | 附注 | 2024年度 | 2023年度 |\n| --- | --- | --- | --- |\n"
        "| 已赚保费 |  |  |  |\n| 营业收入 | 1 | 30 | 40 |",
        page=40, section="财报",
        meta={"table_header": "| 项目 | 附注 | 2024年度 | 2023年度 |\n| --- | --- | --- | --- |",
              "table_part": 1, "table_parts": 2},
    )
    target = corpus.add(
        "| 利息收入 |  | 50 | 60 |", page=40, section="财报",
        meta={"table_header": "| 项目 | 附注 | 2024年度 | 2023年度 |\n| --- | --- | --- | --- |",
              "table_part": 2, "table_parts": 2},
    )
    evidence, = ExtractiveCompressor(corpus.items).compress("营业收入", [target]).evidences
    assert "单位：万元" in evidence.text
    assert "| 利息收入 |  | 50 | 60 |" in evidence.text


@pytest.mark.skipif(
    not _has_smic_index(),
    reason="需要开发者本地的两份财报 chunks.jsonl（含中芯国际跨页续表 chunk）；"
    "公开仓库/Web 上传的其它索引不具备该语料",
)
def test_actual_smic_continuation_tables_recover_source_units():
    items = load_chunks(INDEX_DIR)
    by_id = {item.chunk.chunk_id: item.chunk for item in items}
    compressor = ExtractiveCompressor(items)
    targets = {
        "8312f007e5#331890-1a6f3a": ("331161-712409", 315),
        "8312f007e5#332508-ee73fa": ("331161-712409", 315),
        "8312f007e5#349120-b90365": ("348086-22cb4e", 326),
        "8312f007e5#349770-998191": ("348086-22cb4e", 326),
    }
    for chunk_id, (unit_chunk_suffix, unit_page) in targets.items():
        target = by_id[chunk_id]
        ctx = compressor.index.table(target, 1)
        assert [s.text for s in ctx.captions] == ["单位：万元"]
        compressed = compressor.compress("存货 合同负债 是多少", [
            Hit(target, 0.9, "test")
        ]).evidences[0]
        assert "单位：万元" in compressed.text
        assert compressed.metadata_header == ""
        unit_spans = [s for s in compressed.spans if s.text.strip() == "单位：万元"]
        assert unit_spans
        assert any(
            s.chunk_id.endswith(unit_chunk_suffix) and s.page == unit_page
            for s in unit_spans
        )
        for span in compressed.spans:
            source = by_id[span.chunk_id]
            assert span.text == source.text[span.start - source.start:span.end - source.start]
            assert span.page == source.page
