"""BM25 词法检索（从 rag/eval 迁到产品目录）。

中文分词：两字滑窗 + 单字，不依赖 jieba。
  财报查询是「营业收入」「递延所得税资产」这类精确词，bigram 已经够用；
  单字保留是为了短查询（如「税」）也能命中。

打分（Okapi BM25）：
  score = Σ IDF(t) × tf × (k1+1) / (tf + k1 × (1 - b + b × |d|/avgdl))
  IDF 用 log(1 + (N - df + 0.5) / (df + 0.5))，恒为正，高频词不会变成负分。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

__all__ = ["BM25", "tokenize"]

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_ASCII = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """中文按单字 + 两字滑窗切，英文数字按整词切。"""
    text = text.lower()
    tokens: list[str] = []
    for match in _CJK.finditer(text):
        run = match.group()
        tokens.extend(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    for match in _ASCII.finditer(text):
        tokens.append(match.group())
    return tokens


@dataclass(frozen=True, slots=True)
class _Posting:
    doc: int
    tf: int


class BM25:
    """极简倒排索引 + BM25 打分。"""

    def __init__(self, texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.texts = list(texts)
        self.doc_len: list[int] = []

        postings: dict[str, list[_Posting]] = {}
        for index, text in enumerate(self.texts):
            tokens = tokenize(text)
            self.doc_len.append(len(tokens))
            for token, tf in Counter(tokens).items():
                postings.setdefault(token, []).append(_Posting(index, tf))

        self.postings = postings
        self.n_docs = len(self.texts)
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.idf: dict[str, float] = {
            token: math.log(1 + (self.n_docs - len(items) + 0.5) / (len(items) + 0.5))
            for token, items in postings.items()
        }

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """返回 [(文档下标, 分数)]，按分数降序。"""
        if not self.n_docs:
            return []
        query_tokens = {t for t in tokenize(query) if t in self.postings}
        if not query_tokens:
            return []

        scores: dict[int, float] = {}
        for token in query_tokens:
            idf = self.idf[token]
            for posting in self.postings[token]:
                tf = posting.tf
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[posting.doc] / self.avgdl)
                scores[posting.doc] = scores.get(posting.doc, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)

        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
