"""测试只依赖内存中的文档，可以从仓库根目录直接运行 pytest rag/compressor/tests。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from rag.retriever.base import IndexedChunk  # noqa: E402
from rag.schema import Chunk, Hit, make_chunk_id  # noqa: E402


@pytest.fixture
def corpus():
    class Corpus:
        def __init__(self):
            self.items = []
            self.end = -1

        def add(self, text, *, page=1, doc="doc", section="财报", meta=None,
                start=None, kind=None):
            start = self.end + 1 if start is None else start
            self.end = start + len(text)
            chunk = Chunk(
                make_chunk_id(doc, start, text), doc, text, start, self.end, page, section,
                meta or {}, kind or ("table" if "|" in text else "text"),
            )
            self.items.append(IndexedChunk(chunk, "年报", text))
            return Hit(chunk, 0.8, "rerank")

    return Corpus()
