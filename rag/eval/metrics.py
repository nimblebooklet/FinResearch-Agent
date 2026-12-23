"""检索指标：Recall@k 与 MRR@k。"""

from __future__ import annotations

from statistics import mean
from typing import Sequence

__all__ = ["hit_at_k", "mrr_at_k", "summarize"]


def hit_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """前 k 个结果里有没有命中任一 gold。"""
    gold_set = set(gold)
    return 1.0 if any(item in gold_set for item in ranked[:k]) else 0.0


def mrr_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """第一个命中位置的倒数；没命中为 0。"""
    gold_set = set(gold)
    for rank, item in enumerate(ranked[:k], start=1):
        if item in gold_set:
            return 1.0 / rank
    return 0.0


def summarize(
    ranked_lists: Sequence[Sequence[str]],
    golds: Sequence[Sequence[str]],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """批量算指标。返回 {"recall@5": 0.8, "mrr@10": 0.6, ...}。"""
    if not ranked_lists:
        return {}
    result: dict[str, float] = {}
    for k in ks:
        result[f"recall@{k}"] = mean(hit_at_k(r, g, k) for r, g in zip(ranked_lists, golds))
    result[f"mrr@{max(ks)}"] = mean(mrr_at_k(r, g, max(ks)) for r, g in zip(ranked_lists, golds))
    return result
