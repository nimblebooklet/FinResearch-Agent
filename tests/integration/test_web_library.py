"""独立 SQLite、离线向量与微型 PDF，不使用项目索引或付费接口。"""
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.app import create_app
from backend.library import ImportProblem, active_settings, append_pdf, manifest
from config.settings import load_settings
from rag.indexer.build import load_index


def sample(name):
    w = PdfWriter()
    page = w.add_blank_page(612, 792)
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 70 640 Td ({name} revenue in 2024 was 100.) Tj ET".encode())
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    page[NameObject("/Contents")] = stream
    out = BytesIO()
    w.write(out)
    return out.getvalue()


@pytest.fixture
def cfg(tmp_path):
    return replace(load_settings(), index_dir=tmp_path / "index", raw_dir=tmp_path / "raw",
                   memory_db_path=tmp_path / "memory.db", memory_use_embeddings=False)


def test_append_only_and_rollback(cfg):
    batches = []

    def encode(texts, progress):
        batches.append(texts)
        return [[1, 2]] * len(texts)

    model = SimpleNamespace(name="offline", encode=encode)

    def add(name, prepare=manifest):
        return append_pdf(cfg, sample(name), name + ".pdf", str, prepare, model)

    add("First")
    original = np.load(active_settings(cfg).index_dir / "vectors.npy")
    with pytest.raises(ImportProblem):
        add("First")
    assert len(batches) == 1
    add("Second")
    active = active_settings(cfg)
    assert len(load_index(active)) == 2
    assert len(batches[1]) == 1 and "Second" in batches[1][0]
    assert np.array_equal(original, np.load(active.index_dir / "vectors.npy")[:1])

    def fail(_):
        raise RuntimeError("failed to load")

    with pytest.raises(RuntimeError):
        add("Third", fail)
    assert active_settings(cfg) == active
    assert len(manifest(active)["docs"]) == 2


def test_web_memory_and_history(cfg, tmp_path):
    with TestClient(create_app(tmp_path / "web.db", cfg)) as c:
        assert c.post("/api/documents?name=x.pdf", content=b"bad",
                      headers={"Content-Type": "application/pdf"}).status_code == 422
        row = c.post("/api/runs", json={"query": "以后默认使用合并报表"}).json()
        url = "/api/runs/" + row["id"]
        assert "memory_recalled" in c.get(url + "/events").text
        assert c.get(url).json()["status"] == "done"
        item = c.get("/api/memories").json()[0]
        assert "embedding" not in item and item["value"] == "合并"
        path = "/api/memories/" + item["memory_id"]
        assert c.patch(path, json={"title": "母公司"}).is_success
        assert c.get("/api/memories").json()[0]["value"] == "母公司"
        assert c.delete(path).is_success
        assert not c.get("/api/memories").json()
        assert c.delete("/api/sessions/" + row["session"]).is_success
        assert not c.get("/api/sessions").json()


def test_empty_library_health_upload_guard_and_prompt(cfg, tmp_path):
    import time

    empty = replace(cfg, api_key="", embedding_api_key="", rerank_api_key="")
    with TestClient(create_app(tmp_path / "empty.db", empty)) as c:
        health = c.get("/api/health").json()
        assert health == {
            "ok": True,
            "documents": 0,
            "llm_configured": False,
            "embedding_configured": False,
            "rerank_configured": False,
        }
        assert c.get("/api/library").json()["docs"] == []
        assert c.get("/api/memories").json() == []
        row = c.post(
            "/api/runs", json={"query": "贵州茅台2024年营业收入是多少元？", "memory": False}
        ).json()
        for _ in range(80):
            status = c.get("/api/runs/" + row["id"]).json()
            if status["status"] != "running":
                break
            time.sleep(0.1)
        assert status["status"] == "failed"
        assert "知识库为空" in status["result"]["answer"] and "上传" in status["result"]["answer"]
        bad = c.post(
            "/api/documents?name=x.pdf",
            content=b"bad",
            headers={"Content-Type": "application/pdf"},
        )
        assert bad.status_code == 422
        blocked = c.post(
            "/api/documents?name=x.pdf",
            content=sample("X"),
            headers={"Content-Type": "application/pdf"},
        )
        assert blocked.status_code == 503
        assert "EMBEDDING_API_KEY" in blocked.text
        assert c.get("/api/library").json()["upload"]["status"] == "idle"
