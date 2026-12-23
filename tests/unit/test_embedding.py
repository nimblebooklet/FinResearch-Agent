"""嵌入客户端与 numpy 向量库的单元测试。

不调真实 API：ApiEmbedder 的 _post 用子类替换掉，测的是分批、顺序、校验逻辑。
"""

from __future__ import annotations

import numpy as np
import pytest

from config.settings import Settings
from rag.embedding.api import ApiEmbedder
from storage.vector_store.numpy_store import NumpyVectorStore


class FakeEmbedder(ApiEmbedder):
    """把网络请求换成确定性函数：向量第 0 维 = 文本长度。"""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[list[str]] = []

    def _post(self, batch):  # noqa: ANN001
        self.calls.append(list(batch))
        return [[float(len(text))] + [0.0] * 3 for text in batch]


def make_settings(**overrides) -> Settings:
    base = dict(embedding_api_key="test-key", embedding_batch_size=2, embedding_dim=4)
    base.update(overrides)
    return Settings(**base)


def test_encode_splits_into_batches_and_keeps_order() -> None:
    embedder = FakeEmbedder(make_settings())
    vectors = embedder.encode(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(c) for c in embedder.calls] == [2, 2, 1]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_encode_reports_progress() -> None:
    embedder = FakeEmbedder(make_settings())
    seen: list[tuple[int, int]] = []
    embedder.encode(["a", "b", "c"], progress=lambda d, t: seen.append((d, t)))
    assert seen == [(2, 3), (3, 3)]


def test_missing_key_raises() -> None:
    with pytest.raises(ValueError):
        ApiEmbedder(Settings(embedding_api_key=""))


def test_store_search_returns_best_first() -> None:
    store = NumpyVectorStore()
    store.add(["a", "b", "c"], [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    hits = store.search([1.0, 0.1], k=2)
    assert hits[0][0] == "a"
    assert hits[0][1] >= hits[1][1]


def test_store_normalizes_vectors() -> None:
    store = NumpyVectorStore()
    store.add(["a"], [[3.0, 4.0]])
    # 归一化后查询自身的相似度应为 1
    hits = store.search([3.0, 4.0], k=1)
    assert abs(hits[0][1] - 1.0) < 1e-6


def test_store_roundtrip(tmp_path) -> None:  # noqa: ANN001
    store = NumpyVectorStore()
    store.add(["x", "y"], [[1.0, 0.0], [0.0, 1.0]])
    store.meta = {"model": "fake"}
    store.save(tmp_path)

    loaded = NumpyVectorStore()
    loaded.load(tmp_path)
    assert loaded.size == 2
    assert loaded.meta["model"] == "fake"
    assert loaded.search([0.0, 1.0], k=1)[0][0] == "y"


def test_store_rejects_dimension_mismatch() -> None:
    store = NumpyVectorStore()
    store.add(["a"], [[1.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], k=1)


def test_empty_store_returns_nothing() -> None:
    assert NumpyVectorStore().search([1.0, 0.0], k=3) == []


def test_add_rejects_count_mismatch() -> None:
    store = NumpyVectorStore()
    with pytest.raises(ValueError):
        store.add(["a", "b"], [[1.0, 0.0]])


def test_matrix_is_float32() -> None:
    store = NumpyVectorStore()
    store.add(["a"], [[1.0, 2.0]])
    assert store._matrix.dtype == np.float32  # noqa: SLF001
