"""BM25 与检索指标的单元测试。"""

from __future__ import annotations

from rag.eval.metrics import hit_at_k, mrr_at_k, summarize
from rag.retriever.bm25 import BM25, tokenize


def test_tokenize_chinese_bigram_and_ascii() -> None:
    tokens = tokenize("营业收入 2024 年")
    assert "营业" in tokens and "业收" in tokens and "收入" in tokens
    assert "2024" in tokens


def test_bm25_ranks_matching_doc_first() -> None:
    docs = [
        "贵州茅台 2024 年营业收入为 1700 亿元",
        "公司治理结构说明",
        "员工人数与薪酬政策",
    ]
    index = BM25(docs)
    ranked = [i for i, _ in index.search("营业收入", k=3)]
    assert ranked[0] == 0


def test_bm25_prefers_rare_term() -> None:
    docs = [
        "公司 营业收入 增长",
        "递延所得税资产的确认与计量",
        "营业收入 与 成本 分析",
        "营业收入 明细",
    ]
    index = BM25(docs)
    ranked = [i for i, _ in index.search("递延所得税资产", k=2)]
    assert ranked and ranked[0] == 1


def test_bm25_empty_query_returns_nothing() -> None:
    index = BM25(["甲", "乙"])
    assert index.search("", k=5) == []
    assert index.search("完全没有的词组", k=5) == []


def test_bm25_handles_empty_corpus() -> None:
    index = BM25([])
    assert index.search("任何", k=5) == []


def test_metrics_hit_and_mrr() -> None:
    ranked = ["c3", "c1", "c2"]
    gold = ["c1"]
    assert hit_at_k(ranked, gold, 1) == 0.0
    assert hit_at_k(ranked, gold, 2) == 1.0
    assert mrr_at_k(ranked, gold, 3) == 0.5


def test_metrics_summarize() -> None:
    result = summarize([["a", "b"], ["x", "y"]], [["b"], ["y"]], ks=(1, 2))
    assert result["recall@1"] == 0.0
    assert result["recall@2"] == 1.0
    assert abs(result["mrr@2"] - 0.5) < 1e-9
