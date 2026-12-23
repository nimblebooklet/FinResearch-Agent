"""P6 分层记忆 SQLite 存储：四层记录、主题关联、追踪、墓碑与用户隔离。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from threading import RLock
from typing import Any

from memory.schema import (
    Episode,
    Message,
    SemanticMemory,
    Theme,
    now_iso,
)

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    user_id TEXT NOT NULL, session_id TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, session_id)
);
CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
    turn_id INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
    created_at TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_messages_user_session ON messages(user_id, session_id, turn_id);
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
    companies_json TEXT NOT NULL, periods_json TEXT NOT NULL, metrics_json TEXT NOT NULL,
    dimensions_json TEXT NOT NULL, scope_json TEXT NOT NULL, document_ids_json TEXT NOT NULL,
    intent TEXT NOT NULL, research_status TEXT NOT NULL, summary TEXT NOT NULL,
    source_message_ids_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    dedupe_key TEXT NOT NULL DEFAULT ''
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_episodes_dedupe ON episodes(user_id, dedupe_key)
    WHERE dedupe_key != '';
CREATE INDEX IF NOT EXISTS ix_episodes_user_session ON episodes(user_id, session_id);
CREATE TABLE IF NOT EXISTS episode_sources (
    episode_id TEXT NOT NULL, message_id TEXT NOT NULL,
    PRIMARY KEY (episode_id, message_id),
    FOREIGN KEY (episode_id) REFERENCES episodes(episode_id) ON DELETE CASCADE,
    FOREIGN KEY (message_id) REFERENCES messages(message_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS semantic_memories (
    memory_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, category TEXT NOT NULL,
    key TEXT NOT NULL, value TEXT NOT NULL, applicable_scope_json TEXT NOT NULL,
    source_type TEXT NOT NULL, source_episode_ids_json TEXT NOT NULL,
    source_message_ids_json TEXT NOT NULL, importance REAL NOT NULL,
    confidence REAL NOT NULL, status TEXT NOT NULL, embedding_json TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_accessed_at TEXT,
    superseded_by TEXT, dedupe_key TEXT NOT NULL DEFAULT ''
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_semantic_dedupe ON semantic_memories(user_id, dedupe_key)
    WHERE dedupe_key != '';
CREATE INDEX IF NOT EXISTS ix_semantic_user_status ON semantic_memories(user_id, status);
CREATE TABLE IF NOT EXISTS themes (
    theme_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL,
    description TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    UNIQUE(user_id, kind, name)
);
CREATE TABLE IF NOT EXISTS semantic_themes (
    memory_id TEXT NOT NULL, theme_id TEXT NOT NULL,
    PRIMARY KEY (memory_id, theme_id),
    FOREIGN KEY (memory_id) REFERENCES semantic_memories(memory_id) ON DELETE CASCADE,
    FOREIGN KEY (theme_id) REFERENCES themes(theme_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS episode_themes (
    episode_id TEXT NOT NULL, theme_id TEXT NOT NULL,
    PRIMARY KEY (episode_id, theme_id),
    FOREIGN KEY (episode_id) REFERENCES episodes(episode_id) ON DELETE CASCADE,
    FOREIGN KEY (theme_id) REFERENCES themes(theme_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS session_overrides (
    user_id TEXT NOT NULL, session_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    updated_at TEXT NOT NULL, PRIMARY KEY (user_id, session_id, key)
);
CREATE TABLE IF NOT EXISTS memory_tombstones (
    user_id TEXT NOT NULL, category TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    reason TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, category, key, value)
);
CREATE TABLE IF NOT EXISTS memory_traces (
    trace_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT,
    query TEXT NOT NULL, created_at TEXT NOT NULL, payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_traces_user ON memory_traces(user_id, created_at);
"""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _loads(value: str | None, default: Any = None) -> Any:
    return json.loads(value) if value else default


class MemoryStore:
    """一个数据库文件；所有业务查询必须同时带 user_id。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA busy_timeout = 5000")
            self.conn.executescript(_DDL)
            self.conn.execute(
                "INSERT OR IGNORE INTO meta(key,value) VALUES('schema_version',?)",
                (str(SCHEMA_VERSION),),
            )
            row = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row and int(row["value"]) > SCHEMA_VERSION:
                raise RuntimeError("记忆数据库版本高于当前代码支持版本")
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    # ---- sessions and messages -------------------------------------------
    def ensure_session(self, user_id: str, session_id: str) -> None:
        stamp = now_iso()
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO sessions(user_id,session_id,created_at,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(user_id,session_id) DO UPDATE SET updated_at=excluded.updated_at",
                (user_id, session_id, stamp, stamp),
            )

    def next_turn_id(self, user_id: str, session_id: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(turn_id),0)+1 AS n FROM messages "
                "WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchone()
        return int(row["n"])

    def add_message(self, message: Message) -> bool:
        with self.lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO messages(message_id,user_id,session_id,turn_id,role,"
                "content,created_at,metadata_json) VALUES(?,?,?,?,?,?,?,?)",
                (
                    message.message_id,
                    message.user_id,
                    message.session_id,
                    message.turn_id,
                    message.role,
                    message.content,
                    message.created_at,
                    _json(message.metadata),
                ),
            )
            if cur.rowcount:
                self.ensure_session(message.user_id, message.session_id)
            return bool(cur.rowcount)

    def _message(self, row: sqlite3.Row) -> Message:
        return Message(
            row["message_id"],
            row["user_id"],
            row["session_id"],
            row["turn_id"],
            row["role"],
            row["content"],
            row["created_at"],
            _loads(row["metadata_json"], {}),
        )

    def recent_messages(self, user_id: str, session_id: str, *, limit: int = 12) -> list[Message]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM messages WHERE user_id=? AND session_id=? "
                "ORDER BY turn_id DESC, CASE role WHEN 'user' THEN 0 ELSE 1 END, message_id "
                "LIMIT ?",
                (user_id, session_id, limit),
            ).fetchall()
        return [self._message(r) for r in reversed(rows)]

    def all_messages(self, user_id: str, session_id: str | None = None) -> list[Message]:
        sql = "SELECT * FROM messages WHERE user_id=?"
        params: list[Any] = [user_id]
        if session_id is not None:
            sql += " AND session_id=?"
            params.append(session_id)
        sql += " ORDER BY created_at, turn_id, message_id"
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._message(r) for r in rows]

    def message(self, user_id: str, message_id: str) -> Message | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM messages WHERE user_id=? AND message_id=?", (user_id, message_id)
            ).fetchone()
        return self._message(row) if row else None

    # ---- episodes ---------------------------------------------------------
    def save_episode(self, episode: Episode) -> bool:
        with self.lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO episodes(episode_id,user_id,session_id,companies_json,"
                "periods_json,metrics_json,dimensions_json,scope_json,document_ids_json,intent,"
                "research_status,summary,source_message_ids_json,created_at,updated_at,dedupe_key) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    episode.episode_id,
                    episode.user_id,
                    episode.session_id,
                    _json(list(episode.companies)),
                    _json(list(episode.periods)),
                    _json(list(episode.metrics)),
                    _json(list(episode.dimensions)),
                    _json(list(episode.scope)),
                    _json(list(episode.document_ids)),
                    episode.intent,
                    episode.research_status,
                    episode.summary,
                    _json(list(episode.source_message_ids)),
                    episode.created_at,
                    episode.updated_at,
                    episode.dedupe_key,
                ),
            )
            if cur.rowcount:
                for mid in episode.source_message_ids:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO episode_sources(episode_id,message_id) "
                        "SELECT ?, message_id FROM messages WHERE user_id=? AND message_id=?",
                        (episode.episode_id, episode.user_id, mid),
                    )
            return bool(cur.rowcount)

    def _episode(self, row: sqlite3.Row) -> Episode:
        return Episode(
            row["episode_id"],
            row["user_id"],
            row["session_id"],
            tuple(_loads(row["companies_json"], [])),
            tuple(_loads(row["periods_json"], [])),
            tuple(_loads(row["metrics_json"], [])),
            tuple(_loads(row["dimensions_json"], [])),
            tuple(_loads(row["scope_json"], [])),
            tuple(_loads(row["document_ids_json"], [])),
            row["intent"],
            row["research_status"],
            row["summary"],
            tuple(_loads(row["source_message_ids_json"], [])),
            row["created_at"],
            row["updated_at"],
            row["dedupe_key"],
        )

    def episodes(
        self, user_id: str, session_id: str | None = None, *, limit: int = 20
    ) -> list[Episode]:
        sql = "SELECT * FROM episodes WHERE user_id=?"
        params: list[Any] = [user_id]
        if session_id is not None:
            sql += " AND session_id=?"
            params.append(session_id)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(limit)
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._episode(r) for r in rows]

    def episode(self, user_id: str, episode_id: str) -> Episode | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM episodes WHERE user_id=? AND episode_id=?", (user_id, episode_id)
            ).fetchone()
        return self._episode(row) if row else None

    # ---- semantic memories ----------------------------------------------
    def _semantic(self, row: sqlite3.Row) -> SemanticMemory:
        embedding = _loads(row["embedding_json"])
        return SemanticMemory(
            row["memory_id"],
            row["user_id"],
            row["category"],
            row["key"],
            row["value"],
            _loads(row["applicable_scope_json"], {}),
            row["source_type"],
            tuple(_loads(row["source_episode_ids_json"], [])),
            tuple(_loads(row["source_message_ids_json"], [])),
            row["importance"],
            row["confidence"],
            row["status"],
            tuple(embedding) if embedding else None,
            row["created_at"],
            row["updated_at"],
            row["last_accessed_at"],
            row["superseded_by"],
            row["dedupe_key"],
        )

    def add_semantic(self, memory: SemanticMemory) -> bool:
        with self.lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO semantic_memories(memory_id,user_id,category,key,value,"
                "applicable_scope_json,source_type,source_episode_ids_json,source_message_ids_json,"
                "importance,confidence,status,embedding_json,created_at,updated_at,last_accessed_at,"
                "superseded_by,dedupe_key) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    memory.memory_id,
                    memory.user_id,
                    memory.category,
                    memory.key,
                    memory.value,
                    _json(memory.applicable_scope),
                    memory.source_type,
                    _json(list(memory.source_episode_ids)),
                    _json(list(memory.source_message_ids)),
                    memory.importance,
                    memory.confidence,
                    memory.status,
                    _json(list(memory.embedding)) if memory.embedding is not None else None,
                    memory.created_at,
                    memory.updated_at,
                    memory.last_accessed_at,
                    memory.superseded_by,
                    memory.dedupe_key,
                ),
            )
            return bool(cur.rowcount)

    def semantics(
        self, user_id: str, *, status: str | None = "active", category: str | None = None
    ) -> list[SemanticMemory]:
        sql = "SELECT * FROM semantic_memories WHERE user_id=?"
        params: list[Any] = [user_id]
        if status is not None:
            sql += " AND status=?"
            params.append(status)
        if category is not None:
            sql += " AND category=?"
            params.append(category)
        sql += " ORDER BY created_at, memory_id"
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._semantic(r) for r in rows]

    def semantic(self, user_id: str, memory_id: str) -> SemanticMemory | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM semantic_memories WHERE user_id=? AND memory_id=?",
                (user_id, memory_id),
            ).fetchone()
        return self._semantic(row) if row else None

    def find_semantic_dedupe(self, user_id: str, dedupe_key: str) -> SemanticMemory | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM semantic_memories WHERE user_id=? AND dedupe_key=?",
                (user_id, dedupe_key),
            ).fetchone()
        return self._semantic(row) if row else None

    def update_semantic(self, memory: SemanticMemory) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE semantic_memories SET category=?, key=?, value=?, applicable_scope_json=?,"
                "source_type=?, source_episode_ids_json=?, source_message_ids_json=?, importance=?,"
                "confidence=?, status=?, embedding_json=?, updated_at=?, last_accessed_at=?,"
                "superseded_by=?, dedupe_key=? WHERE user_id=? AND memory_id=?",
                (
                    memory.category,
                    memory.key,
                    memory.value,
                    _json(memory.applicable_scope),
                    memory.source_type,
                    _json(list(memory.source_episode_ids)),
                    _json(list(memory.source_message_ids)),
                    memory.importance,
                    memory.confidence,
                    memory.status,
                    _json(list(memory.embedding)) if memory.embedding is not None else None,
                    memory.updated_at,
                    memory.last_accessed_at,
                    memory.superseded_by,
                    memory.dedupe_key,
                    memory.user_id,
                    memory.memory_id,
                ),
            )

    def touch_semantic(
        self, user_id: str, memory_ids: Iterable[str], at: str | None = None
    ) -> None:
        ids = list(dict.fromkeys(memory_ids))
        if not ids:
            return
        stamp = at or now_iso()
        with self.lock, self.conn:
            self.conn.executemany(
                "UPDATE semantic_memories SET last_accessed_at=? WHERE user_id=? AND memory_id=?",
                [(stamp, user_id, mid) for mid in ids],
            )

    def delete_semantic(self, user_id: str, memory_id: str) -> bool:
        with self.lock, self.conn:
            cur = self.conn.execute(
                "DELETE FROM semantic_memories WHERE user_id=? AND memory_id=?",
                (user_id, memory_id),
            )
            return bool(cur.rowcount)

    # ---- themes ------------------------------------------------------------
    def _theme(self, row: sqlite3.Row) -> Theme:
        return Theme(
            row["theme_id"],
            row["user_id"],
            row["kind"],
            row["name"],
            row["description"],
            row["created_at"],
            row["updated_at"],
        )

    def ensure_theme(self, user_id: str, kind: str, name: str, description: str = "") -> Theme:
        stamp = now_iso()
        with self.lock, self.conn:
            row = self.conn.execute(
                "SELECT * FROM themes WHERE user_id=? AND kind=? AND name=?",
                (user_id, kind, name),
            ).fetchone()
            if row:
                return self._theme(row)
            from uuid import uuid4

            theme_id = f"th_{uuid4().hex[:16]}"
            self.conn.execute(
                "INSERT INTO themes(theme_id,user_id,kind,name,description,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (theme_id, user_id, kind, name, description, stamp, stamp),
            )
            return Theme(theme_id, user_id, kind, name, description, stamp, stamp)

    def themes(self, user_id: str, *, kind: str | None = None) -> list[Theme]:
        sql = "SELECT * FROM themes WHERE user_id=?"
        params: list[Any] = [user_id]
        if kind is not None:
            sql += " AND kind=?"
            params.append(kind)
        sql += " ORDER BY kind, name"
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._theme(r) for r in rows]

    def theme(self, user_id: str, theme_id: str) -> Theme | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM themes WHERE user_id=? AND theme_id=?", (user_id, theme_id)
            ).fetchone()
        return self._theme(row) if row else None

    def link_semantic_theme(self, memory_id: str, theme_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO semantic_themes(memory_id,theme_id) VALUES(?,?)",
                (memory_id, theme_id),
            )

    def link_episode_theme(self, episode_id: str, theme_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO episode_themes(episode_id,theme_id) VALUES(?,?)",
                (episode_id, theme_id),
            )

    def semantic_themes(self, user_id: str, memory_id: str) -> list[Theme]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT t.* FROM themes t JOIN semantic_themes st ON st.theme_id=t.theme_id "
                "WHERE t.user_id=? AND st.memory_id=? ORDER BY t.kind,t.name",
                (user_id, memory_id),
            ).fetchall()
        return [self._theme(r) for r in rows]

    def episode_themes(self, user_id: str, episode_id: str) -> list[Theme]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT t.* FROM themes t JOIN episode_themes et ON et.theme_id=t.theme_id "
                "WHERE t.user_id=? AND et.episode_id=? ORDER BY t.kind,t.name",
                (user_id, episode_id),
            ).fetchall()
        return [self._theme(r) for r in rows]

    def theme_memory_ids(self, user_id: str, theme_id: str) -> list[str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT st.memory_id FROM semantic_themes st JOIN semantic_memories sm "
                "ON sm.memory_id=st.memory_id WHERE sm.user_id=? AND st.theme_id=?",
                (user_id, theme_id),
            ).fetchall()
        return [r["memory_id"] for r in rows]

    def theme_episode_ids(self, user_id: str, theme_id: str) -> list[str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT et.episode_id FROM episode_themes et JOIN episodes e "
                "ON e.episode_id=et.episode_id WHERE e.user_id=? AND et.theme_id=?",
                (user_id, theme_id),
            ).fetchall()
        return [r["episode_id"] for r in rows]

    def theme_messages(self, user_id: str, theme_id: str) -> list[Message]:
        """主题 → Episode → 原始消息；只返回该用户的数据。"""
        with self.lock:
            rows = self.conn.execute(
                "SELECT DISTINCT m.* FROM messages m "
                "JOIN episode_sources es ON es.message_id=m.message_id "
                "JOIN episode_themes et ON et.episode_id=es.episode_id "
                "WHERE et.theme_id=? AND m.user_id=? ORDER BY m.turn_id,m.message_id",
                (theme_id, user_id),
            ).fetchall()
        return [self._message(r) for r in rows]

    def episode_messages(self, user_id: str, episode_id: str) -> list[Message]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT m.* FROM messages m JOIN episode_sources es ON es.message_id=m.message_id "
                "WHERE es.episode_id=? AND m.user_id=? ORDER BY m.turn_id,m.message_id",
                (episode_id, user_id),
            ).fetchall()
        return [self._message(r) for r in rows]

    # ---- overrides, tombstones, traces -----------------------------------
    def set_session_override(self, user_id: str, session_id: str, key: str, value: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO session_overrides(user_id,session_id,key,value,updated_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(user_id,session_id,key) DO UPDATE SET "
                "value=excluded.value,updated_at=excluded.updated_at",
                (user_id, session_id, key, value, now_iso()),
            )

    def session_overrides(self, user_id: str, session_id: str) -> dict[str, str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT key,value FROM session_overrides WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    def clear_session_override(self, user_id: str, session_id: str, key: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "DELETE FROM session_overrides WHERE user_id=? AND session_id=? AND key=?",
                (user_id, session_id, key),
            )

    def add_tombstone(
        self, user_id: str, category: str, key: str, value: str, reason: str = "user_deleted"
    ) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO memory_tombstones"
                "(user_id,category,key,value,reason,created_at) "
                "VALUES(?,?,?,?,?,?)",
                (user_id, category, key, value, reason, now_iso()),
            )

    def tombstones(self, user_id: str) -> list[dict[str, str]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT category,key,value,reason,created_at FROM memory_tombstones "
                "WHERE user_id=? "
                "ORDER BY created_at",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def remove_tombstone(self, user_id: str, category: str, key: str, value: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "DELETE FROM memory_tombstones "
                "WHERE user_id=? AND category=? AND key=? AND value=?",
                (user_id, category, key, value),
            )

    def add_trace(
        self,
        user_id: str,
        session_id: str | None,
        query: str,
        payload: dict,
        *,
        trace_id: str | None = None,
    ) -> str:
        from uuid import uuid4

        trace_id = trace_id or f"tr_{uuid4().hex[:16]}"
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO memory_traces"
                "(trace_id,user_id,session_id,query,created_at,payload_json) "
                "VALUES(?,?,?,?,?,?) ON CONFLICT(trace_id) DO UPDATE SET "
                "payload_json=excluded.payload_json, query=excluded.query, "
                "session_id=excluded.session_id",
                (trace_id, user_id, session_id, query, now_iso(), _json(payload)),
            )
        return trace_id

    def traces(self, user_id: str, session_id: str | None = None, *, limit: int = 20) -> list[dict]:
        sql = "SELECT * FROM memory_traces WHERE user_id=?"
        params: list[Any] = [user_id]
        if session_id is not None:
            sql += " AND session_id=?"
            params.append(session_id)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(limit)
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "trace_id": r["trace_id"],
                "query": r["query"],
                "session_id": r["session_id"],
                "created_at": r["created_at"],
                **_loads(r["payload_json"], {}),
            }
            for r in rows
        ]

    def trace(self, user_id: str, trace_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM memory_traces WHERE user_id=? AND trace_id=?",
                (user_id, trace_id),
            ).fetchone()
        if not row:
            return None
        return {
            "trace_id": row["trace_id"],
            "query": row["query"],
            "session_id": row["session_id"],
            "created_at": row["created_at"],
            **_loads(row["payload_json"], {}),
        }

    # ---- deletion ----------------------------------------------------------
    def delete_research(self, user_id: str, episode_ids: list[str]) -> int:
        """在同一事务移除历史事件、其来源消息、研究语义及关联索引。"""
        with self.lock, self.conn:
            args = (user_id, _json(episode_ids))
            self.conn.execute(
                "DELETE FROM messages WHERE user_id=? AND message_id IN ("
                "SELECT s.message_id FROM episode_sources s JOIN episodes e USING(episode_id) "
                "WHERE e.user_id=? AND e.episode_id IN (SELECT value FROM json_each(?)))",
                (user_id, *args),
            )
            self.conn.execute(
                "DELETE FROM semantic_memories WHERE user_id=? "
                "AND category IN ('research_history','pending_context') AND EXISTS ("
                "SELECT 1 FROM json_each(source_episode_ids_json) "
                "WHERE value IN (SELECT value FROM json_each(?)))", args,
            )
            count = self.conn.execute(
                "DELETE FROM episodes WHERE user_id=? "
                "AND episode_id IN (SELECT value FROM json_each(?))", args,
            ).rowcount
            self.conn.execute(
                "DELETE FROM themes WHERE user_id=? AND NOT EXISTS ("
                "SELECT 1 FROM episode_themes e WHERE e.theme_id=themes.theme_id) "
                "AND NOT EXISTS (SELECT 1 FROM semantic_themes s WHERE s.theme_id=themes.theme_id)",
                (user_id,),
            )
            return count

    def clear_session(self, user_id: str, session_id: str) -> dict[str, int]:
        with self.lock, self.conn:
            ep_ids = [
                r["episode_id"]
                for r in self.conn.execute(
                    "SELECT episode_id FROM episodes WHERE user_id=? AND session_id=?",
                    (user_id, session_id),
                ).fetchall()
            ]
            result = {"messages": 0, "episodes": len(ep_ids)}
            if ep_ids:
                self.conn.executemany(
                    "DELETE FROM semantic_memories WHERE user_id=? AND source_type != 'preference' "
                    "AND EXISTS (SELECT 1 FROM json_each(source_episode_ids_json) "
                    "WHERE json_each.value=?)",
                    [(user_id, eid) for eid in ep_ids],
                )
            result["messages"] = self.conn.execute(
                "DELETE FROM messages WHERE user_id=? AND session_id=?", (user_id, session_id)
            ).rowcount
            self.conn.execute(
                "DELETE FROM episodes WHERE user_id=? AND session_id=?", (user_id, session_id)
            )
            self.conn.execute(
                "DELETE FROM session_overrides WHERE user_id=? AND session_id=?",
                (user_id, session_id),
            )
            self.conn.execute(
                "DELETE FROM sessions WHERE user_id=? AND session_id=?", (user_id, session_id)
            )
            return result

    def clear_user(self, user_id: str) -> dict[str, int]:
        with self.lock, self.conn:
            counts = {}
            for table in (
                "semantic_memories",
                "episodes",
                "messages",
                "themes",
                "session_overrides",
                "memory_tombstones",
                "memory_traces",
                "sessions",
            ):
                counts[table] = self.conn.execute(
                    f"DELETE FROM {table} WHERE user_id=?", (user_id,)
                ).rowcount
            return counts

    def counts(self, user_id: str) -> dict[str, int]:
        tables = ("messages", "episodes", "semantic_memories", "themes", "memory_traces")
        with self.lock:
            return {
                table: int(
                    self.conn.execute(
                        f"SELECT COUNT(*) AS n FROM {table} WHERE user_id=?", (user_id,)
                    ).fetchone()["n"]
                )
                for table in tables
            }
