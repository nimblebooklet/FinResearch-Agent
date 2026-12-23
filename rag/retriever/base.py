"""检索的公共类型与索引加载。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

from rag.schema import Chunk, Hit

__all__ = ["IndexedChunk", "Retriever", "load_chunks", "CHUNKS_FILE"]

CHUNKS_FILE = "chunks.jsonl"


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    """索引里的一条记录：Chunk 本体 + 建索引时用的文本 + 文档标题。"""

    chunk: Chunk
    doc_title: str
    index_text: str

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


def _to_chunk(record: dict) -> Chunk:
    return Chunk(
        chunk_id=record["chunk_id"],
        doc_id=record["doc_id"],
        text=record["text"],
        start=int(record.get("start", 0)),
        end=int(record.get("end", 0)),
        page=int(record.get("page", 0)),
        section=record.get("section", ""),
        meta=record.get("meta") or {},
        kind=record.get("kind", "text"),
    )


def load_chunks(index_dir: Path) -> list[IndexedChunk]:
    path = Path(index_dir) / CHUNKS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"索引不存在：{path}，先跑 python -m rag.indexer.build")
    items: list[IndexedChunk] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            items.append(IndexedChunk(
                chunk=_to_chunk(record),
                doc_title=record.get("doc_title", ""),
                index_text=record.get("index_text") or record["text"],
            ))
    return items


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> Sequence[Hit]:
        ...
