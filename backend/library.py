"""Web 文库。只编码新增 PDF，完成后用同盘指针切换只读索引快照。"""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from pypdf import PdfReader

from rag.embedding.api import ApiEmbedder
from rag.indexer.build import build_index, load_index
from storage.vector_store.numpy_store import NumpyVectorStore


class ImportProblem(Exception):
    pass


def active_settings(cfg):
    pointer = cfg.index_dir / "web-current"
    if not pointer.exists():
        return cfg
    return replace(cfg, index_dir=cfg.index_dir / pointer.read_text().strip())


def manifest(cfg):
    path = cfg.index_dir / "manifest.json"
    return json.loads(path.read_bytes()) if path.exists() else {"docs": []}


def append_pdf(base, data, title, notify, prepare, embed=None):
    cfg = active_settings(base)
    old = manifest(cfg)
    digest = hashlib.sha1(data).hexdigest()[:10]
    if any(d["doc_id"] == digest for d in old["docs"]):
        raise ImportProblem("这份 PDF 已经在知识库中")
    root = base.index_dir
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        source = stage / (digest + ".pdf")
        source.write_bytes(data)
        notify("解析 PDF 与表格")
        try:
            reader = PdfReader(source)
            if reader.is_encrypted or not 0 < len(reader.pages) <= 1000:
                raise ImportProblem("请使用未加密且不超过 1000 页的 PDF")
            new_cfg = replace(cfg, index_dir=stage)
            new = build_index(new_cfg, [source], verbose=False)
        except ImportProblem:
            raise
        except Exception as exc:
            raise ImportProblem("无法解析该 PDF，请检查文件") from exc
        records = load_index(new_cfg)
        if not records:
            raise ImportProblem("未提取到文字，目前仅支持文本型 PDF")
        doc = new["docs"][0]
        doc["web"] = True
        doc["source"] = title
        if doc["title"] == digest:
            doc["title"] = Path(title).stem
            for r in records:
                r["doc_title"] = doc["title"]
                r["index_text"] = r["index_text"].replace(digest, doc["title"], 1)
        embed = embed or ApiEmbedder(cfg)
        old_ids = []
        if old["docs"]:
            previous = NumpyVectorStore()
            previous.load(cfg.index_dir)
            old_ids = json.loads((cfg.index_dir / "vector_ids.json").read_bytes())
            if (
                previous.meta.get("model") != embed.name
                or old_ids != [r["chunk_id"] for r in load_index(cfg)]
                or previous.size != len(old_ids)
            ):
                raise ImportProblem("现有索引或向量模型不匹配，未执行追加")
        notify(f"向量化 · 0 / {len(records)}")
        vectors = embed.encode(
            [r["index_text"] for r in records],
            progress=lambda n, total: notify(f"向量化 · {n} / {total}"),
        )
        notify("合并索引")
        added = NumpyVectorStore()
        added.add([r["chunk_id"] for r in records], vectors)
        if not np.isfinite(added.matrix).all() or not np.all(added.matrix.any(axis=1)):
            raise ImportProblem("向量无效，未更新索引")
        added.meta = {"model": embed.name, "source": "chunks.jsonl"}
        added.save(stage)
        ids = old_ids + [r["chunk_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ImportProblem("分块编号重复")
        if old_ids:
            if previous.matrix.shape[1] != added.matrix.shape[1]:
                raise ImportProblem("向量维度不一致")
            np.save(stage / "vectors.npy", np.concatenate([previous.matrix, added.matrix]))
            (stage / "vector_ids.json").write_text(json.dumps(ids))
            meta = stage / "vector_meta.json"
            meta.write_text(json.dumps(dict(json.loads(meta.read_bytes()), count=len(ids))))
        new.update(docs=old["docs"] + [doc], chunk_count=len(ids))
        (stage / "manifest.json").write_text(json.dumps(new), encoding="utf8")
        with (stage / "chunks.jsonl").open("wb") as sink:
            if old_ids:
                with (cfg.index_dir / "chunks.jsonl").open("rb") as src:
                    shutil.copyfileobj(src, sink)
            for r in records:
                sink.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
        files = root / "web-files"
        files.mkdir(exist_ok=True)
        version = "web-" + uuid4().hex
        target = root / version
        source.replace(files / source.name)
        target.mkdir()
        try:
            for item in stage.iterdir():
                item.replace(target / item.name)
            bundle = prepare(replace(base, index_dir=target))
            marker = stage / "current"
            marker.write_text(version)
            marker.replace(root / "web-current")
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise
        return bundle, doc
