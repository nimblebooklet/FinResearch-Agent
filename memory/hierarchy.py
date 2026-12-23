"""Theme / Semantic 的领域聚合、混合排序与 Token 估算。"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from memory.extractor import parse_query
from memory.schema import Episode, MemoryContext, SemanticMemory, Theme, estimate_tokens


@dataclass(frozen=True)
class ThemeScore:
    theme: Theme
    score: float
    lexical: float
    semantic: float


@dataclass(frozen=True)
class MemoryScore:
    memory: SemanticMemory
    score: float
    similarity: float
    entity_match: float
    recency: float
    importance: float
    topic_match: float


class EmbeddingRuntime:
    """可降级的向量运行时；相同文本只编码一次，单独统计请求次数。"""

    def __init__(self, embedder=None):
        self.embedder = embedder
        self.cache: dict[str, tuple[float, ...]] = {}
        self.calls = 0

    @property
    def available(self) -> bool:
        return self.embedder is not None

    def vectors(self, texts: Iterable[str]) -> tuple[dict[str, tuple[float, ...]], int]:
        unique = list(dict.fromkeys(t for t in texts if t))
        missing = [t for t in unique if t not in self.cache]
        used_calls = 0
        if missing and self.embedder is not None:
            try:
                values = self.embedder.encode(missing)
                used_calls = 1
                for text, vec in zip(missing, values, strict=True):
                    arr = np.asarray(vec, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        arr = arr / norm
                    self.cache[text] = tuple(float(x) for x in arr)
            except Exception:
                # 向量不可用时只依赖字段/关键词分数。
                pass
        self.calls += used_calls
        return {t: self.cache[t] for t in unique if t in self.cache}, used_calls


def cosine(a: tuple[float, ...] | None, b: tuple[float, ...] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    x, y = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if not nx or not ny:
        return 0.0
    return float(max(0.0, min(1.0, float(x @ y / (nx * ny)))))


def _char_bigrams(text: str) -> set[str]:
    cleaned = "".join(text.split())
    return {cleaned[i : i + 2] for i in range(max(0, len(cleaned) - 1))}


def lexical_score(query: str, text: str) -> float:
    q, t = _char_bigrams(query), _char_bigrams(text)
    if not q or not t:
        return 0.0
    return len(q & t) / len(q | t)


def _scope_values(memory: SemanticMemory) -> dict[str, Any]:
    return memory.applicable_scope if isinstance(memory.applicable_scope, dict) else {}


def entity_match(query: str, memory: SemanticMemory) -> float:
    parsed = parse_query(query)
    scope = _scope_values(memory)
    text = " ".join(str(v) for v in scope.values()) + " " + memory.key + " " + memory.value
    checks: list[float] = []
    if parsed.companies:
        checks.append(1.0 if any(c in text for c in parsed.companies) else 0.0)
    if parsed.periods:
        checks.append(1.0 if any(p in text for p in parsed.periods) else 0.0)
    if parsed.metrics or parsed.dimensions:
        terms = list(parsed.metrics) + list(parsed.dimensions)
        checks.append(1.0 if any(t in text for t in terms) else 0.0)
    return sum(checks) / len(checks) if checks else 0.5


def recency_score(stamp: str | None, *, half_life_days: float = 30.0) -> float:
    if not stamp:
        return 0.5
    try:
        dt = datetime.fromisoformat(stamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        age = max(0.0, (datetime.now(UTC) - dt).total_seconds() / 86400)
        return float(0.5 ** (age / half_life_days))
    except (ValueError, TypeError):
        return 0.5


def episode_theme_specs(episode: Episode) -> list[tuple[str, str, str]]:
    specs: list[tuple[str, str, str]] = []
    for company in episode.companies:
        specs.append(("company", company, f"{company}的研究事件"))
    for dim in episode.dimensions:
        specs.append(("topic", dim, f"{dim}研究主题"))
    if not episode.dimensions:
        for metric in episode.metrics[:2]:
            specs.append(("topic", metric, f"{metric}研究主题"))
    return list(dict.fromkeys(specs))


def semantic_theme_specs(memory: SemanticMemory) -> list[tuple[str, str, str]]:
    if memory.category == "research_interest":
        return [("interest", memory.value, f"用户研究兴趣：{memory.value}")]
    if memory.category == "output_preference":
        return [("preference", "输出格式", "用户输出展示偏好")]
    if memory.category == "preference" and memory.key == "report_scope":
        return [("preference", "财务口径", "用户默认报表口径偏好")]
    if memory.category in ("preference", "pending_context"):
        return [
            (
                "preference",
                "用户偏好" if memory.category == "preference" else "未完成研究",
                memory.category,
            )
        ]
    specs: list[tuple[str, str, str]] = []
    scope = _scope_values(memory)
    for company in scope.get("companies", []) or []:
        specs.append(("company", company, f"{company}的历史研究背景"))
    for dim in scope.get("dimensions", []) or []:
        specs.append(("topic", dim, f"{dim}研究主题"))
    return specs


def rank_themes(
    themes: list[Theme],
    query: str,
    query_embedding: tuple[float, ...] | None,
    *,
    memories_by_theme: dict[str, list[SemanticMemory]] | None = None,
    limit: int = 3,
) -> list[ThemeScore]:
    memories_by_theme = memories_by_theme or {}
    scored: list[ThemeScore] = []
    for theme in themes:
        lexical = lexical_score(query, theme.name + " " + theme.description)
        if theme.name and theme.name in query:
            lexical = max(lexical, 0.9)
        sem = 0.0
        for memory in memories_by_theme.get(theme.theme_id, []):
            sem = max(sem, cosine(query_embedding, memory.embedding))
            sem = max(sem, 0.6 * lexical_score(query, memory.value + " " + memory.key))
        score = 0.65 * sem + 0.35 * lexical
        scored.append(ThemeScore(theme, score, lexical, sem))
    scored.sort(key=lambda x: (-x.score, x.theme.kind, x.theme.name))
    return scored[:limit]


def rank_semantics(
    query: str,
    memories: list[SemanticMemory],
    query_embedding: tuple[float, ...] | None,
    *,
    theme_names: set[str],
    memory_themes: dict[str, set[str]],
    limit: int = 6,
    degraded: bool = False,
) -> list[MemoryScore]:
    scored: list[MemoryScore] = []
    parsed = parse_query(query)
    query_terms = set(parsed.metrics) | set(parsed.dimensions)
    for memory in memories:
        if memory.status != "active":
            continue
        similarity = cosine(query_embedding, memory.embedding)
        if degraded or similarity == 0.0:
            similarity = max(similarity, lexical_score(query, memory.key + " " + memory.value))
        em = entity_match(query, memory)
        rec = recency_score(memory.updated_at)
        imp = max(0.0, min(1.0, memory.importance))
        overlap_names = memory_themes.get(memory.memory_id, set()) & theme_names
        topic = 1.0 if overlap_names or any(t in memory.value for t in query_terms) else 0.0
        score = 0.40 * similarity + 0.25 * em + 0.15 * rec + 0.10 * imp + 0.10 * topic
        scored.append(MemoryScore(memory, score, similarity, em, rec, imp, topic))
    scored.sort(key=lambda x: (-x.score, x.memory.memory_id))
    return scored[:limit]


def context_text(context: MemoryContext) -> str:
    """供 trace Token 估算与可选 prompt 提示；明确标记不可作为财报证据。"""
    parts = ["以下仅是用户偏好与历史研究背景，不可作为财报事实、原文引用或计算依据。"]
    if context.preferences:
        parts.append("偏好：" + json.dumps(context.preferences, ensure_ascii=False))
    if context.research_context:
        parts.append("研究背景：" + json.dumps(context.research_context, ensure_ascii=False))
    if context.episodes:
        parts.append("历史事件：" + json.dumps(context.episodes, ensure_ascii=False))
    if context.messages:
        parts.append("历史消息：" + json.dumps(context.messages, ensure_ascii=False))
    return "\n".join(parts)


def context_tokens(context: MemoryContext) -> int:
    return estimate_tokens(context_text(context))
