"""向量模型接口。

为什么是 Protocol 不是基类：建库和检索只需要「给我一堆文本，返回一堆等长向量」，
谁实现都行——API、本地模型、测试用的假实现。
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

__all__ = ["Embedder"]


@runtime_checkable
class Embedder(Protocol):
    """文本 -> 向量。返回的向量必须已按 L2 归一化（余弦相似度 = 点积）。"""

    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        ...
