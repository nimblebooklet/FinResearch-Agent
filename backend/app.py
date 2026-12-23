"""本地单用户服务。请求只传会话编号，用户由宿主绑定。"""

import asyncio
import json
import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.progress import Cancelled, emit, observer
from backend.library import ImportProblem, active_settings, append_pdf, manifest
from config.settings import load_settings
from graph.builder import SingleAgent
from graph.deps import Dependencies
from memory import MemoryService
from memory.extractor import MemoryProposal, _allowed_proposal


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    session: str | None = None
    mode: Literal["auto", "fast", "deep"] = "auto"
    memory: bool = True
    doc_id: str | None = None


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def create_app(path=Path("data/workspace.db"), settings=None):
    @contextmanager
    def db():
        conn = sqlite3.connect(path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def prepare(cfg):
        base = Dependencies.from_settings(cfg)
        docs = {d["doc_id"]: d for d in manifest(cfg)["docs"]}
        agents = {True: SingleAgent(replace(base, memory=api.state.mem)), False: SingleAgent(base)}
        return agents, docs

    @asynccontextmanager
    async def lifespan(app):
        cfg = settings or load_settings()
        path.parent.mkdir(parents=True, exist_ok=True)
        with db() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS events(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,run TEXT,data TEXT);
                CREATE INDEX IF NOT EXISTS by_run ON events(run,seq);
                CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,session TEXT,
                    query TEXT,status TEXT,result TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP);
                UPDATE runs SET status='failed' WHERE status='running';
            """)
        app.state.cfg = cfg
        app.state.upload = {"status": "idle"}
        app.state.upload_lock = Lock()
        mem = MemoryService.from_settings(cfg, "local-user")
        app.state.mem = mem
        app.state.bundle = prepare(active_settings(cfg))
        with ThreadPoolExecutor(max_workers=1) as pool:
            app.state.pool = pool
            yield
        mem.close()

    api = FastAPI(lifespan=lifespan)

    def worker(rid, sid, q):
        def publish(kind, data):
            with db() as c:
                row = c.execute("SELECT status FROM runs WHERE id=?", (rid,)).fetchone()
                if not row or row[0] != "running":
                    raise Cancelled()
                c.execute(
                    "INSERT INTO events(run,data) VALUES (?,?)",
                    (rid, json.dumps(dict(data, type=kind), ensure_ascii=False)),
                )

        token = observer.set(publish)
        try:
            emit("run_started")
            result = api.state.bundle[0][q.memory].ask(
                q.query, session_id=sid if q.memory else None, doc_id=q.doc_id, mode=q.mode
            )
            status = "failed" if result.status == "error" else "done"
            data = result.to_dict()
            if result.status == "error":
                cfg = api.state.cfg
                missing = []
                if not cfg.has_api_key:
                    missing.append("DEEPSEEK_API_KEY")
                if not cfg.has_embedding_key:
                    missing.append("EMBEDDING_API_KEY")
                if missing and "知识库为空" not in result.answer:
                    data["answer"] = (
                        "模型服务尚未配置完整（缺少 " + "、".join(missing)
                        + "）。请在项目根目录的 .env 中填写后重启服务。\n"
                        + str(data.get("answer") or "")
                    )
            payload = json.dumps(data, ensure_ascii=False)
        except Cancelled:
            return
        except Exception:
            logging.exception("run failed %s", rid)
            status, payload = "failed", None
        finally:
            observer.reset(token)
        with db() as c:
            c.execute(
                "UPDATE runs SET status=?,result=? WHERE id=? AND status='running'",
                (status, payload, rid),
            )

    @api.post("/api/runs")
    def submit(q: Question):
        q.query = q.query.strip()
        if not q.query or (q.doc_id and q.doc_id not in api.state.bundle[1]):
            raise HTTPException(422, "请检查问题或文档")
        sid, rid = q.session or uuid4().hex, uuid4().hex
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute("SELECT 1 FROM runs WHERE status='running'").fetchone():
                raise HTTPException(409, "已有研究正在运行，请稍后再试")
            if not q.session:
                c.execute("INSERT INTO sessions VALUES (?,?)", (sid, q.query[:32]))
            elif not c.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
                raise HTTPException(404, "会话不存在")
            c.execute(
                "INSERT INTO runs(id,session,query,status) VALUES (?,?,?,'running')",
                (rid, sid, q.query),
            )
        api.state.pool.submit(worker, rid, sid, q)
        return {"id": rid, "session": sid}

    @api.get("/api/health")
    def health():
        cfg = api.state.cfg
        return {
            "ok": True,
            "documents": len(api.state.bundle[1]),
            "llm_configured": bool(cfg.has_api_key),
            "embedding_configured": bool(cfg.has_embedding_key),
            "rerank_configured": bool(cfg.has_rerank_key),
        }

    def runs(where, key):
        with db() as c:
            rows = c.execute("SELECT * FROM runs WHERE " + where + " ORDER BY rowid", (key,))
            return [dict(dict(r), result=json.loads(r["result"] or "null")) for r in rows]

    @api.get("/api/runs/{rid}")
    def run(rid: str):
        rows = runs("id=?", rid)
        if not rows:
            raise HTTPException(404, "任务不存在")
        return rows[0]

    @api.post("/api/runs/{rid}/cancel")
    def cancel(rid: str):
        with db() as c:
            c.execute("UPDATE runs SET status='cancelled' WHERE id=? AND status='running'", (rid,))
        return run(rid)

    @api.get("/api/runs/{rid}/events")
    def events(rid: str):
        async def stream():
            seq = 0
            while True:
                with db() as c:
                    state = c.execute("SELECT status FROM runs WHERE id=?", (rid,)).fetchone()
                    rows = c.execute(
                        "SELECT seq,data FROM events WHERE run=? AND seq>? ORDER BY seq",
                        (rid, seq),
                    ).fetchall()
                for row in rows:
                    seq, data = row
                    yield f"data: {data}\n\n"
                if not state or state[0] != "running":
                    status = state[0] if state else "failed"
                    yield "data: " + json.dumps({"type": "end", "status": status}) + "\n\n"
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @api.get("/api/documents")
    def documents():
        return {k: d["title"] for k, d in api.state.bundle[1].items()}

    @api.get("/api/library")
    def library():
        return {"docs": list(api.state.bundle[1].values()), "upload": api.state.upload}

    @api.get("/api/documents/{doc_id}/pdf")
    def pdf(doc_id: str):
        doc = api.state.bundle[1].get(doc_id)
        if not doc:
            raise HTTPException(404, "未知文档")
        cfg = api.state.cfg
        base = cfg.index_dir / "web-files" if doc.get("web") else cfg.raw_dir
        name = doc_id + ".pdf" if doc.get("web") else doc["source"]
        file = (base / name).resolve()
        if file.parent != base.resolve() or not file.is_file():
            raise HTTPException(404, "原始文件不存在")
        return FileResponse(file, media_type="application/pdf")

    def ingest(data, name):
        def notify(stage):
            api.state.upload = {"status": "running", "stage": stage, "name": name}

        try:
            bundle, doc = append_pdf(api.state.cfg, data, name, notify, prepare)
            api.state.bundle = bundle
            api.state.upload = {
                "status": "done",
                "stage": "已索引",
                "name": name,
                "id": doc["doc_id"],
            }
        except ImportProblem as exc:
            api.state.upload = {"status": "failed", "stage": str(exc), "name": name}
        except Exception:
            logging.exception("PDF import failed")
            api.state.upload = {
                "status": "failed",
                "stage": "导入失败，请检查向量服务与索引",
                "name": name,
            }
        finally:
            api.state.upload_lock.release()

    @api.post("/api/documents", status_code=202)
    async def upload(request: Request, name: str):
        if (
            request.headers.get("content-type") != "application/pdf"
            or Path(name).name != name
            or not name.lower().endswith(".pdf")
            or not 4 < len(name) <= 180
        ):
            raise HTTPException(422, "请上传 PDF 文件")
        if not api.state.upload_lock.acquire(blocking=False):
            raise HTTPException(409, "请等待上一份文档完成")
        try:
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > 50 * 1024 * 1024:
                    raise HTTPException(413, "文件超过 50 MB")
                data.extend(chunk)
            if not data.startswith(b"%PDF-"):
                raise HTTPException(422, "文件不是有效 PDF")
            if not api.state.cfg.has_embedding_key:
                raise HTTPException(
                    503,
                    "未配置 Embedding API Key：请在项目根目录 .env 中设置 "
                    "EMBEDDING_API_KEY 并重启服务。",
                )
            api.state.upload = {"status": "running", "stage": "等待处理", "name": name}
            api.state.pool.submit(ingest, data, name)
        except BaseException:
            api.state.upload_lock.release()
            raise
        return {"ok": True}

    @api.get("/api/reports")
    def reports():
        with db() as c:
            return [
                dict(r)
                for r in c.execute("""
                SELECT id,session,query,created FROM runs WHERE status='done'
                AND json_type(result,'$.report')='object' ORDER BY rowid DESC
            """)
            ]

    @api.get("/api/memories")
    def memories():
        mem = api.state.mem
        rows = mem.list_memories()
        for item in rows:
            item.pop("embedding", None)
            item["sources"] = [
                msg.content
                for mid in item["source_message_ids"]
                if (msg := mem.store.message(mem.user_id, mid)) and msg.role == "user"
            ]
        return rows

    @api.patch("/api/memories/{mid}")
    def update(mid: str, body: Rename):
        mem = api.state.mem
        current = mem.get_memory(mid)
        if not current:
            raise HTTPException(404, "记忆不存在")
        value = body.title.strip()
        if not value or not _allowed_proposal(
            MemoryProposal(current["category"], current["key"], value)
        ):
            raise HTTPException(422, "不支持该偏好值")
        try:
            return mem.update_memory(mid, value)
        except ValueError:
            raise HTTPException(409, "请检查输入是否重复") from None

    @api.delete("/api/memories/{mid}")
    def forget(mid: str):
        try:
            return {"ok": api.state.mem.delete_memory(mid)}
        except KeyError:
            raise HTTPException(404, "记忆不存在") from None

    @api.get("/api/sessions")
    def sessions():
        with db() as c:
            return [
                dict(r)
                for r in c.execute("""
                SELECT s.*,max(r.rowid) AS latest FROM sessions s
                JOIN runs r ON s.id=r.session GROUP BY s.id ORDER BY latest DESC
            """)
            ]

    @api.get("/api/sessions/{sid}")
    def history(sid: str):
        return runs("session=?", sid)

    @api.patch("/api/sessions/{sid}")
    def rename(sid: str, q: Rename):
        if not q.title.strip():
            raise HTTPException(422, "标题不能为空")
        with db() as c:
            if not c.execute(
                "UPDATE sessions SET title=? WHERE id=?", (q.title.strip(), sid)
            ).rowcount:
                raise HTTPException(404, "会话不存在")
        return {"ok": True}

    @api.delete("/api/sessions/{sid}")
    def remove(sid: str):
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute(
                "SELECT 1 FROM runs WHERE session=? AND status='running'", (sid,)
            ).fetchone():
                raise HTTPException(409, "请先结束当前任务")
            if not c.execute("DELETE FROM sessions WHERE id=?", (sid,)).rowcount:
                raise HTTPException(404, "会话不存在")
            api.state.mem.clear_session(sid)
            c.execute(
                "DELETE FROM events WHERE run IN (SELECT id FROM runs WHERE session=?)", (sid,)
            )
            c.execute("DELETE FROM runs WHERE session=?", (sid,))
        return {"ok": True}

    return api


app = create_app()
dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))
