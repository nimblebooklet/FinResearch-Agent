"""建向量：chunks.jsonl -> vectors.npy。

把「切块产物」和「向量产物」分开是两个文件，因为它们的失败原因完全不同：
  build.py   失败通常是 PDF 解析问题（本机）
  vectors.py 失败通常是 API/网络/配额问题（远端）
混在一起排查会很痛苦。

用法：
  python -m rag.indexer.vectors
"""

from __future__ import annotations

import time

from config.settings import Settings, load_settings
from rag.embedding.api import ApiEmbedder
from rag.indexer.build import load_index
from storage.vector_store.numpy_store import NumpyVectorStore

__all__ = ["build_vectors"]


def build_vectors(settings: Settings, *, verbose: bool = True) -> dict:
    records = load_index(settings)
    if not records:
        raise RuntimeError("索引为空，先跑 python -m rag.indexer.build")

    texts = [record["index_text"] for record in records]
    embedder = ApiEmbedder(settings)

    started = time.time()
    if verbose:
        print(f"编码 {len(texts)} 个块 | 模型 {embedder.name} | 批 {embedder.batch_size}")

    step = embedder.batch_size * 10

    def progress(done: int, total: int) -> None:
        if verbose and (done == total or done % step < embedder.batch_size):
            print(f"  {done:>5}/{total}  {done / total * 100:5.1f}%  {time.time() - started:4.0f}s")

    vectors = embedder.encode(texts, progress=progress)

    store = NumpyVectorStore()
    store.add([record["chunk_id"] for record in records], vectors)
    store.meta = {"model": embedder.name, "source": "chunks.jsonl"}
    store.save(settings.index_dir)

    if verbose:
        print(f"完成：{store.size} 条 | 维度 {embedder.dim} | 用时 {time.time() - started:.0f}s")
        print(f"输出：{settings.index_dir}")
    return store.meta


def main() -> None:
    build_vectors(load_settings())


if __name__ == "__main__":
    main()
