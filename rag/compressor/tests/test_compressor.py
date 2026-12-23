from dataclasses import replace
from unittest.mock import Mock

from rag.compressor import ExtractiveCompressor
from rag.compressor.compressor_eval import retained
from rag.reranker import RerankedRetriever


def test_reranked_and_fallback_hits_flow_into_compressor(corpus):
    text = replace(corpus.add("市场风险。"), source="hybrid")
    row = corpus.add("| 指标 | 2024年 |\n| --- | --- |\n| 存货 | -123.40 |")
    hybrid, scorer = Mock(), Mock()
    hybrid.search.return_value = [text, replace(row, source="hybrid")]
    hybrid.by_id = {i.chunk.chunk_id: i for i in corpus.items}
    scorer.rerank.return_value = [(row.chunk.chunk_id, 0.99), (text.chunk.chunk_id, 0.2)]
    pipeline = RerankedRetriever(hybrid, scorer, candidate_k=30)
    pipe = ExtractiveCompressor(corpus.items)
    q = "2024年存货是多少？"
    result = pipe.compress(q, pipeline.search(q))
    assert result.evidences[0].source == "rerank"
    assert result.evidences[0].score == 0.99
    assert retained(result, {row.chunk.chunk_id}, ["-123.40"])
    assert not retained(result, {row.chunk.chunk_id}, ["123.40"])
    scorer.rerank.side_effect = TimeoutError()
    fallback = pipe.compress(q, pipeline.search(q))
    assert fallback.evidences[0].source == text.source
    assert fallback.evidences[1].chunk_id == row.chunk.chunk_id


def test_repeated_id_and_identical_evidence(corpus):
    a = corpus.add("上年收入为123万元。")
    b = corpus.add(a.chunk.text)
    c = corpus.add(a.chunk.text, doc="others")
    result = ExtractiveCompressor(corpus.items).compress("上年收入", [a, a, b, c])
    assert result.context_text.count("上年收入为123万元。") == 2
    first, other = result.evidences
    assert {s.chunk_id for s in first.spans} == {a.chunk.chunk_id, b.chunk.chunk_id}
    assert first.rank == 1 and first.score == a.score and first.source == a.source
    assert first.doc_id != other.doc_id


def test_overlapping_same_page_text(corpus):
    first = corpus.add("货币资金增加。经营支出减少。")
    second = corpus.add("经营支出减少。费用率下降。", start=len("货币资金增加。"))
    result = ExtractiveCompressor(corpus.items).compress("经营支出", [second, first])
    assert "货币资金增加。经营支出减少。费用率下降。" in result.context_text
    assert len(result.evidences) == 1 and len(result.evidences[0].spans) == 2


def test_eval_growth_needs_both_values_in_correct_source(corpus):
    a = corpus.add("本年金额123万元。")
    b = corpus.add("上年金额145万元。")
    result = ExtractiveCompressor(corpus.items).compress("增长", [a, b])
    gold = {a.chunk.chunk_id}
    assert retained(result, gold, ["123"])
    assert not retained(result, gold, ["123", "145"])
    assert not retained(result, gold, ["145"])


def test_mode_baselines_preserve_original_and_only_trim_whole_blocks(corpus):
    a = corpus.add("本年金额123万元。")
    b = corpus.add("上年金额145万元。")
    pipe = ExtractiveCompressor(corpus.items)
    full = pipe.compress("金额", [a, b], mode="original", max_tokens=0)
    assert len(full.evidences) == 2 and full.compression_ratio == 0
    minimal = pipe.compress("金额", [a, b], mode="budget", max_tokens=1)
    assert not minimal.evidences
    assert minimal.original_tokens == full.compressed_tokens
