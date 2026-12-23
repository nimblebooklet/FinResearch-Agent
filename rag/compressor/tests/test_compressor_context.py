import pytest

from rag.compressor import CompressionConfig, ExtractiveCompressor

TABLE = "| 项目 | 2024年 |\n| --- | --- |\n| 存货 | 125.34 |"


@pytest.mark.parametrize("kwargs", [
    {"doc": "elsewhere"}, {"start": 1000}, {"page": 4}, {"page": 2, "section": "新节"},
    {"section": "不同的章节"},
])
def test_do_not_cross_docs_gaps_or_ambiguous_page_breaks(corpus, kwargs):
    corpus.add("母公司资产负债表\n单位：元")
    hit = corpus.add(TABLE, **kwargs)
    body = ExtractiveCompressor(corpus.items).compress("存货", [hit]).context_text
    assert "母公司" not in body and "单位" not in body


def test_local_unit_wins_and_lookback_can_be_disabled(corpus):
    corpus.add("合并资产负债表\n单位：元")
    a = corpus.add("单位：万元\n" + TABLE)
    corpus.add("母公司资产负债表\n单位：元")
    b = corpus.add(TABLE)
    pipe = ExtractiveCompressor(corpus.items, config=CompressionConfig(context_lookback=0))
    assert "单位" not in pipe.compress("存货", [b]).context_text
    body = ExtractiveCompressor(corpus.items).compress("存货", [a]).context_text
    assert "万元" in body and "单位：元" not in body


def test_split_title_can_establish_continuity_across_pages(corpus):
    previous = corpus.add("公司治理\n七、财务数据\n单位：万元", section="六、其他")
    hit = corpus.add(TABLE, page=2, section="七、财务数据")
    result = ExtractiveCompressor(corpus.items).compress("存货", [hit])
    unit = result.evidences[0].spans[0]
    assert unit.chunk_id == previous.chunk.chunk_id and unit.page == 1
    assert unit.text == "单位：万元"


def test_keep_different_reporting_scopes_and_provenance(corpus):
    hits = []
    for label in ("合并资产负债表", "母公司资产负债表"):
        corpus.add(f"其他内容\n{label}\n2024年12月31日\n单位：元 币种：人民币")
        hits.append(corpus.add(TABLE))
    result = ExtractiveCompressor(corpus.items).compress("2024年存货", hits)
    assert len(result.evidences) == 2
    assert "合并资产负债表" in result.evidences[0].text
    assert "母公司资产负债表" in result.evidences[1].text
    assert "其他内容" not in result.context_text
    by_id = {i.chunk.chunk_id: i.chunk for i in corpus.items}
    for e in result.evidences:
        for span in e.spans:
            c = by_id[span.chunk_id]
            assert span.text == c.text[span.start-c.start:span.end-c.start]
            assert span.text in e.text
