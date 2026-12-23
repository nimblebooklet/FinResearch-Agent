"""候选挖掘的单元测试：纯函数，不调 API。"""

from __future__ import annotations

from rag.eval.qa.harvest import Candidate, clean_metric, company_of, growth_answer, parse_table

TABLE = """| 主要会计数据 | 2024年 | 2023年 |
| --- | --- | --- |
| 营业收入 | 170,899,152,276.34 | 147,693,604,994.14 |
| 净利润 | 86,228,146,421.62 | 74,734,071,550.75 |"""

CONTINUATION = """| 45,775,517,043.29 | 36,155,460,624.46 |
| 38,845,154,206.94 | 50,123,020,401.65 |"""


def test_parse_table_returns_header_and_rows() -> None:
    parsed = parse_table(TABLE)
    assert parsed is not None
    header, rows = parsed
    assert header[0] == "主要会计数据"
    assert len(rows) == 2
    assert rows[0][0] == "营业收入"


def test_parse_table_rejects_continuation_without_separator() -> None:
    assert parse_table(CONTINUATION) is None


def test_parse_table_rejects_plain_text() -> None:
    assert parse_table("这是一段普通正文，没有表格。") is None


def test_clean_metric_strips_numbering_prefixes() -> None:
    assert clean_metric("一、营业总收入") == "营业总收入"
    assert clean_metric("（二）净利润") == "净利润"
    assert clean_metric("其中：利息费用") == "利息费用"
    assert clean_metric("营业收入") == "营业收入"


def test_company_of_maps_titles() -> None:
    assert company_of("贵州茅台酒股份有限公司2024年年度报告") == "贵州茅台"
    assert company_of("中芯招股书") == "中芯国际"
    assert company_of("某公司年报") == "某公司年报"


def test_growth_answer_computes_rate() -> None:
    cand = Candidate(
        kind="growth", doc_title="x", company="c", metric="营业收入", unit="元",
        page=1, section="s", chunk_id="id",
        year="2024", value="110", year_old="2023", value_old="100",
    )
    assert growth_answer(cand) == "10.00%"


def test_growth_answer_handles_zero_base() -> None:
    cand = Candidate(
        kind="growth", doc_title="x", company="c", metric="m", unit="",
        page=1, section="s", chunk_id="id",
        year="2024", value="110", year_old="2023", value_old="0",
    )
    assert growth_answer(cand) == ""
