import json
from pathlib import Path

import pytest

from rag.compressor import ExtractiveCompressor

CASES = Path(__file__).parent / "fixtures" / "compressor_cases.jsonl"
HEADER = "| 指标 | 2024年 | 2023年 |\n| --- | --- | --- |"
ROWS = "| 营业收入 | -1,278.30 | 875.00 |\n| 营业成本 | 77 | 21 |\n| 净利润 | -1 | 3 |"


@pytest.mark.parametrize("case", [json.loads(s) for s in CASES.read_text("utf8").splitlines()])
def test_table_cases(corpus, case):
    text = f"单位：万元\n{HEADER}\n{ROWS}\n注：含税金额，变动为-4.14%。"
    hit = corpus.add(text)
    result = ExtractiveCompressor(corpus.items).compress(case["q"], [hit])
    body = result.context_text
    assert HEADER in body and "单位：万元" in body and "变动为-4.14%" in body
    for row in ROWS.splitlines():
        if any(name in row for name in case["keep"]):
            assert row in body
    assert all(name not in body for name in case["drop"])
    assert hit.chunk.text == text


def test_multi_header_and_repeated_years(corpus):
    sub = "| 项目 | 金额 | 金额 |"
    new = "|  | 2024年末 | 2023年末 |"
    table = f"{HEADER}\n{sub}\n{ROWS}\n{new}\n| 总资产 | 145 | 142 |"
    hit = corpus.add(table)
    pipe = ExtractiveCompressor(corpus.items)
    body = pipe.compress("总资产是多少", [hit]).context_text
    assert new in body and sub in body and "145" in body and "净利润" not in body
    assert new not in pipe.compress("净利润是多少", [hit]).context_text


def test_broken_column_count_keeps_whole_table(corpus):
    text = HEADER + "\n" + ROWS + "\n| 合计 | 30 |"
    hit = corpus.add(text)
    result = ExtractiveCompressor(corpus.items).compress("净利润", [hit])
    assert text in result.context_text


def test_continuation_recovers_header_subheader_and_sources(corpus):
    def meta(i):
        return {"table_part": i, "table_parts": 3, "table_header": HEADER}

    prefix = corpus.add("合并利润表\n单位：元")
    first = corpus.add(HEADER + "\n| 项目 | 金额 | 金额 |\n| 其他项目 | 5 | 6 |", meta=meta(1))
    corpus.add("| 其他业务 | 0 | 0 |", meta=meta(2))
    last = corpus.add(ROWS, meta=meta(3))
    evidence, = ExtractiveCompressor(corpus.items).compress("净利润", [last]).evidences
    assert HEADER in evidence.text and "金额 | 金额" in evidence.text
    assert "单位：元" in evidence.text and "合并利润表" in evidence.text
    assert "其他业务" not in evidence.text and "营业成本" not in evidence.text
    assert {s.chunk_id for s in evidence.spans} == {
        hit.chunk.chunk_id for hit in (prefix, first, last)
    }
    assert evidence.metadata_header == ""


def test_orphan_header_never_gets_fake_offsets(corpus):
    hit = corpus.add(ROWS, meta={"table_part": 2, "table_header": HEADER})
    e, = ExtractiveCompressor().compress("净利润", [hit]).evidences
    assert e.metadata_header == HEADER
    assert HEADER in e.text and ROWS in e.text
    assert all(s.text in hit.chunk.text for s in e.spans)
