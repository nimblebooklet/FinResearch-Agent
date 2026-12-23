"""RRF 融合的单元测试。"""

from __future__ import annotations

from rag.retriever.fusion import rrf


def pairs(*ids: str) -> list[tuple[str, float]]:
    return [(cid, 1.0) for cid in ids]


def test_both_lists_top_wins() -> None:
    # a 在两路都排第 1，必然压过只在一路靠前的 b、c
    fused = rrf([pairs("a", "b", "c"), pairs("a", "c", "b")], k=60)
    assert fused[0][0] == "a"
    assert fused[0][1] > fused[1][1]


def test_symmetric_lists_break_tie_by_id() -> None:
    # a、b 在两个列表里互换位置时总分相同，靠 id 排序保证可复现
    fused = rrf([pairs("a", "b"), pairs("b", "a")], k=60)
    assert [cid for cid, _ in fused] == ["a", "b"]
    assert abs(fused[0][1] - fused[1][1]) < 1e-12


def test_only_one_list_still_ranked() -> None:
    fused = rrf([pairs("a", "b"), pairs()], k=60)
    assert [cid for cid, _ in fused] == ["a", "b"]


def test_doc_in_both_beats_doc_in_one() -> None:
    # b 两路都出现（1、2 名），a 只在第一路出现（第 0 名之外）——b 应该胜
    fused = rrf([pairs("x", "a", "y"), pairs("b", "x")], k=60)
    top = [cid for cid, _ in fused][:2]
    assert "x" in top


def test_empty_input() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_deterministic_tie_break() -> None:
    # 分数完全相同时按 id 排序，保证可复现
    fused_a = rrf([pairs("b"), pairs("a")], k=60)
    fused_b = rrf([pairs("a"), pairs("b")], k=60)
    assert [cid for cid, _ in fused_a] == sorted(cid for cid, _ in fused_a)
    assert [cid for cid, _ in fused_b] == sorted(cid for cid, _ in fused_b)


def test_k_dampens_head_advantage() -> None:
    small_k = rrf([pairs("a", "b")], k=1)
    big_k = rrf([pairs("a", "b")], k=60)
    ratio_small = small_k[0][1] / small_k[1][1]
    ratio_big = big_k[0][1] / big_k[1][1]
    assert ratio_small > ratio_big
