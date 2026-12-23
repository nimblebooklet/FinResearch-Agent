"""numpy 向量库：全量矩阵 + 一次矩阵乘法。

为什么不用 FAISS：
  当前 1,997 个块、1024 维，一个查询 = 1997×1024 次乘法 ≈ 2 百万次浮点运算，
  numpy 几十毫秒就完了。FAISS 解决的是百万级以上的规模，这里用不上，
  多一个 C++ 依赖反而增加部署风险。等块数过 10 万再换。

落盘格式（data/index/）：
  vectors.npy       float32 [N, dim]，已 L2 归一化
  vector_ids.json   第 i 行对应哪个 chunk_id
  vector_meta.json  模型名、维度、条数、构建时间
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from storage.vector_store.base import VectorStore

__all__ = ["NumpyVectorStore", "VECTORS_FILE", "IDS_FILE", "META_FILE"]

VECTORS_FILE = "vectors.npy"
IDS_FILE = "vector_ids.json"
META_FILE = "vector_meta.json"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """按行 L2 归一化；零向量保持为零，不产生 NaN。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class NumpyVectorStore(VectorStore):
    def __init__(self) -> None:
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        self.meta: dict = {}

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"向量必须是二维，当前形状 {matrix.shape}")
        if len(ids) != matrix.shape[0]:
            raise ValueError(f"id 数 {len(ids)} 与向量数 {matrix.shape[0]} 不一致")
        self._matrix = _normalize(matrix)
        self._ids = list(ids)

    def search(self, vector: Sequence[float], k: int = 10) -> list[tuple[str, float]]:
        if self._matrix is None or not self._ids:
            return []
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self._matrix.shape[1]:
            raise ValueError(f"查询维度 {query.shape[0]} 与索引维度 {self._matrix.shape[1]} 不一致")
        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm

        scores = self._matrix @ query  # 已归一化 -> 点积即余弦
        top = int(min(k, scores.shape[0]))
        # argpartition 只保证前 k 个是最大的，不排序；再对这小段排序
        candidates = np.argpartition(-scores, top - 1)[:top]
        ordered = candidates[np.argsort(-scores[candidates])]
        return [(self._ids[i], float(scores[i])) for i in ordered]

    def save(self, directory: Path) -> None:
        if self._matrix is None:
            raise RuntimeError("没有向量可保存")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self._matrix)
        (directory / IDS_FILE).write_text(
            json.dumps(self._ids, ensure_ascii=False), encoding="utf-8"
        )
        meta = {
            **self.meta,
            "count": len(self._ids),
            "dim": int(self._matrix.shape[1]),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (directory / META_FILE).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self, directory: Path) -> None:
        directory = Path(directory)
        self._matrix = np.load(directory / VECTORS_FILE)
        self._ids = json.loads((directory / IDS_FILE).read_text(encoding="utf-8"))
        meta_path = directory / META_FILE
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    @property
    def size(self) -> int:
        return len(self._ids)

    @property
    def matrix(self) -> np.ndarray | None:
        """归一化后的向量矩阵（只读用途：算文档质心等）。"""
        return self._matrix
