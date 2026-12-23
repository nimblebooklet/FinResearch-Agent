import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from rag.compressor import ExtractiveCompressor  # noqa: E402
from rag.retriever import IndexedChunk  # noqa: E402
from rag.schema import Chunk, Hit, make_chunk_id  # noqa: E402


@pytest.fixture
def context():
    items = []
    start = 100
    for text, kind in [
        ("存货中包括原材料。", "text"),
        ("合并资产负债表\n单位：万元", "text"),
        ("| 项目 | 2024年末 |\n| --- | --- |\n| 存货 | 125.34 |", "table"),
    ]:
        chunk = Chunk(
            make_chunk_id("doc", start, text), "doc", text, start, start + len(text),
            12, "财务报告", kind=kind,
        )
        items.append(IndexedChunk(chunk, "示例公司年报", text))
        start = chunk.end + 1
    hits = [Hit(items[i].chunk, 0.88, "rerank") for i in (0, 0, 2)]
    return ExtractiveCompressor(items).compress("2024年末存货是多少？", hits)


@pytest.fixture
def reply():
    return json.dumps({
        "status": "answered",
        "claims": [{"text": "合并存货为125.34万元。", "evidence_ids": ["E3"]}],
        "limitations": [],
    }, ensure_ascii=False)
