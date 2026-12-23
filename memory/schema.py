"""P6 分层记忆的领域类型、短期上下文与可解释追踪对象。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

CATEGORIES = (
    "preference",
    "research_interest",
    "research_history",
    "output_preference",
    "pending_context",
)

MEMORY_STATUS = ("active", "superseded", "deleted")


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:16]}"


@dataclass(frozen=True)
class Message:
    message_id: str
    user_id: str
    session_id: str
    turn_id: int
    role: str
    content: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    user_id: str
    session_id: str
    companies: tuple[str, ...]
    periods: tuple[str, ...]
    metrics: tuple[str, ...]
    dimensions: tuple[str, ...]
    scope: tuple[str, ...]
    document_ids: tuple[str, ...]
    intent: str
    research_status: str
    summary: str
    source_message_ids: tuple[str, ...]
    created_at: str
    updated_at: str
    dedupe_key: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SemanticMemory:
    memory_id: str
    user_id: str
    category: str
    key: str
    value: str
    applicable_scope: dict[str, Any] = field(default_factory=dict)
    source_type: str = "user_explicit"
    source_episode_ids: tuple[str, ...] = ()
    source_message_ids: tuple[str, ...] = ()
    importance: float = 0.5
    confidence: float = 1.0
    status: str = "active"
    embedding: tuple[float, ...] | None = None
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    last_accessed_at: str | None = None
    superseded_by: str | None = None
    dedupe_key: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Theme:
    theme_id: str
    user_id: str
    kind: str
    name: str
    description: str
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SessionContext:
    current_companies: list[str] = field(default_factory=list)
    current_periods: list[str] = field(default_factory=list)
    current_metrics: list[str] = field(default_factory=list)
    current_dimensions: list[str] = field(default_factory=list)
    current_scope: str = ""
    current_document_ids: list[str] = field(default_factory=list)
    pending_clarification: str = ""
    recent_messages: list[dict[str, str]] = field(default_factory=list)
    company_candidates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MemoryContext:
    """仅允许用于路由提示、研究背景与展示偏好；绝不作为财报证据。"""

    session_context: dict[str, Any] = field(default_factory=dict)
    preferences: dict[str, Any] = field(default_factory=dict)
    research_context: dict[str, Any] = field(default_factory=dict)
    memory_ids: list[str] = field(default_factory=list)
    episodes: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MemoryTrace:
    trace_id: str = ""
    used: bool = False
    query: str = ""
    resolved_query: str = ""
    is_followup: bool = False
    memory_ids: list[str] = field(default_factory=list)
    levels: list[str] = field(default_factory=list)
    candidate_counts: dict[str, int] = field(default_factory=dict)
    expanded: list[dict[str, str]] = field(default_factory=list)
    stop_reason: str = ""
    inherited_fields: list[str] = field(default_factory=list)
    overridden_fields: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    needs_clarification: bool = False
    elapsed_ms: float = 0.0
    extra_llm_calls: int = 0
    embedding_calls: int = 0
    context_tokens: int = 0
    turn_id: int | None = None
    writes: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MemoryResolution:
    original_query: str
    resolved_query: str
    is_followup: bool = False
    inherited_fields: list[str] = field(default_factory=list)
    overridden_fields: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification: str = ""
    memory_context: MemoryContext | None = None
    memory_trace: MemoryTrace | None = None
    handled_direct: bool = False
    direct_answer: str = ""
    resolved_session_context: dict[str, Any] = field(default_factory=dict)
    preferences_applied: list[dict[str, Any]] = field(default_factory=list)
    turn_id: int | None = None

    def to_dict(self) -> dict:
        return {
            "original_query": self.original_query,
            "resolved_query": self.resolved_query,
            "is_followup": self.is_followup,
            "inherited_fields": self.inherited_fields,
            "overridden_fields": self.overridden_fields,
            "needs_clarification": self.needs_clarification,
            "clarification": self.clarification,
            "memory_context": self.memory_context.to_dict() if self.memory_context else None,
            "memory_trace": self.memory_trace.to_dict() if self.memory_trace else None,
            "handled_direct": self.handled_direct,
            "direct_answer": self.direct_answer,
            "resolved_session_context": self.resolved_session_context,
            "preferences_applied": self.preferences_applied,
            "turn_id": self.turn_id,
        }


def estimate_tokens(text: str) -> int:
    """中文按字符保守估算，只用于记忆上下文预算，不作为模型 token 账。"""
    return max(1, (len(text) + 1) // 2)
