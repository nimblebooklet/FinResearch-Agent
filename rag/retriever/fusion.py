"""融合：Reciprocal Rank Fusion。

只融合排名，不融合分数——BM25 分数无上界、余弦在 -1~1，直接相加是拿米加厘米。
代价是丢掉了分数里的信息，换来的是「不需要调参、对量纲不敏感」。

RRF(d) = Σ 1 / (k + rank_i(d))
  k 越大，头部优势越弱，越抗某一路的偶然噪声（默认 60，行业惯例）。
"""

from __future__ import annotations

from typing import Sequence

__all__ = ["rrf"]


def rrf(
    ranked_lists: Sequence[Sequence[tuple[str, float]]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """多路排名 -> 一个融合排名。返回 [(id, rrf 分数)]，降序。

    分数相同时按 id 排，保证每次运行结果一致（否则评测不可复现）。
    """
    scores: dict[str, float] = {}
    for index, ranked in enumerate(ranked_lists):
        weight = weights[index] if weights else 1.0
        for rank, (chunk_id, _score) in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
