import pytest

from rag.compressor import CompressionConfig, ExtractiveCompressor, HeuristicTokenCounter


class Characters:
    def count(self, text):
        return len(text)


def test_never_cut_large_rows_or_labels(corpus):
    big = corpus.add("| 项目 | 金额 |\n| --- | --- |\n| 营收 | " + "1234" * 80 + " |")
    small = corpus.add("本年收入为1万元。")
    pipe = ExtractiveCompressor(corpus.items, counter=Characters())
    out = pipe.compress("营收", [big, small], max_tokens=60)
    assert out.budget_exhausted
    assert out.context_text.startswith("[E2]") and "1234" not in out.context_text
    assert out.compressed_tokens == len(out.context_text) <= 60
    assert out.token_count_method == "Characters"


def test_zero_and_invalid_budget(corpus):
    pipe = ExtractiveCompressor()
    hit = corpus.add("一段正文。")
    assert pipe.compress("问题", [hit], max_tokens=0).context_text == ""
    assert pipe.compress("问题", [hit], max_tokens=0).budget_exhausted
    assert not pipe.compress("问题", []).budget_exhausted
    with pytest.raises(ValueError):
        pipe.compress("问题", [hit], max_tokens=-1)
    with pytest.raises(ValueError):
        CompressionConfig(safety_margin=1)
    with pytest.raises(ValueError):
        pipe.compress(" ", [hit])


def test_core_has_priority_over_high_rank_neighbors(corpus):
    a = corpus.add("采购情况良好。" * 10 + "运费增加5万元。" + "产能充足。" * 10)
    b = corpus.add("运输成本发生变化。")
    config = CompressionConfig(min_text_chars=0, neighbor_sentences=10)
    pipe = ExtractiveCompressor(corpus.items, config=config, counter=Characters())
    result = pipe.compress("运费增加多少", [a, b], max_tokens=80)
    assert len(result.evidences) == 2
    assert "运费增加5万元。" in result.context_text and "运输成本" in result.context_text
    assert "采购情况" not in result.context_text and result.budget_exhausted


def test_estimated_budget_includes_margin_separators_and_citations(corpus):
    hits = [corpus.add(f"费用为{i}万元。") for i in range(10)]
    pipe = ExtractiveCompressor(corpus.items)
    for limit in range(0, 300, 13):
        result = pipe.compress("费用", hits, max_tokens=limit)
        assert result.compressed_tokens == HeuristicTokenCounter().count(result.context_text)
        assert result.compressed_tokens <= limit * 0.85
