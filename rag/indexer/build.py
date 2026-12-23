"""离线建库：PDF -> data/index/chunks.jsonl。

这是第一次把「解析 → 切块 → 契约」串成一条可复现的流水线：
  - 输入：data/raw/*.pdf
  - 输出：data/index/chunks.jsonl（每行一个块）+ manifest.json（本次建库的元信息）

为什么存 index_text 而不是运行时再拼：
  索引文本是「检索时真正被看到的内容」，把它落盘才能事后检查
  「那 587 个续表块到底有没有把表头拼进去」。

用法：
  python -m rag.indexer.build
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from config.settings import Settings, load_settings
from rag.chunker.base import SplitConfig
from rag.chunker.heading import HeadingChunker
from rag.indexer.base import build_index_text
from rag.parser.pdf import PdfParser

__all__ = ["build_index", "discover_pdfs", "load_index", "CHUNKS_FILE", "MANIFEST_FILE"]

CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


def discover_pdfs(directory: Path) -> list[Path]:
    return sorted(Path(directory).glob("*.pdf"))


def build_index(
    settings: Settings,
    sources: Sequence[Path] | None = None,
    *,
    split_config: SplitConfig | None = None,
    verbose: bool = True,
) -> dict:
    """建库并落盘，返回 manifest。"""
    paths = list(sources) if sources else discover_pdfs(settings.raw_dir)
    if not paths:
        raise FileNotFoundError(f"{settings.raw_dir} 下没有 PDF")

    config = split_config or SplitConfig()
    parser = PdfParser()
    chunker = HeadingChunker(config)
    settings.ensure_dirs()

    docs_meta: list[dict] = []
    total_chunks = 0
    started = time.time()

    chunks_path = settings.index_dir / CHUNKS_FILE
    with chunks_path.open("w", encoding="utf-8") as sink:
        for path in paths:
            doc_started = time.time()
            document, blocks = parser.parse(path)
            chunks = chunker.split(document, blocks)

            for chunk in chunks:
                record = {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": document.title,
                    "page": chunk.page,
                    "section": chunk.section,
                    "kind": chunk.kind,
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                    "index_text": build_index_text(chunk, document.title),
                    "meta": chunk.meta,
                }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")

            tables = sum(1 for c in chunks if c.kind == "table")
            docs_meta.append({
                "source": path.name,
                "doc_id": document.doc_id,
                "title": document.title,
                "pages": document.meta.get("pages"),
                "blocks": len(blocks),
                "chunks": len(chunks),
                "table_chunks": tables,
            })
            total_chunks += len(chunks)
            if verbose:
                print(f"  {path.name:<20} blocks={len(blocks):>6} chunks={len(chunks):>5} "
                      f"tables={tables:>4}  {time.time() - doc_started:.1f}s")

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - started, 1),
        "chunk_count": total_chunks,
        "docs": docs_meta,
        "config": {
            "target_size": config.target_size,
            "min_size": config.min_size,
            "max_size": config.max_size,
            "hard_overlap": config.hard_overlap,
            "heading_gap_ratio": config.heading_gap_ratio,
        },
    }
    (settings.index_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if verbose:
        size_mb = chunks_path.stat().st_size / 1024 / 1024
        print(f"完成：{len(docs_meta)} 篇，{total_chunks} 块，"
              f"{size_mb:.1f} MB，用时 {time.time() - started:.1f}s")
        print(f"输出：{chunks_path}")
    return manifest


def load_index(settings: Settings) -> list[dict]:
    """读回 chunks.jsonl。"""
    path = settings.index_dir / CHUNKS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"索引不存在：{path}，先跑 python -m rag.indexer.build")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    settings = load_settings()
    build_index(settings)


if __name__ == "__main__":
    main()
