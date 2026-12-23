"""P6 记忆服务：上下文补全、分层检索、写入演化与可解释追踪。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from memory.evolution import MemoryEvolution
from memory.extractor import (
    COMPANY_ALIASES,
    Directive,
    MemoryProposal,
    companies_in,
    extract_directives,
    is_financial_question,
    parse_query,
)
from memory.hierarchy import (
    EmbeddingRuntime,
    episode_theme_specs,
    rank_semantics,
    rank_themes,
    semantic_theme_specs,
)
from memory.schema import (
    Episode,
    MemoryContext,
    MemoryResolution,
    MemoryTrace,
    Message,
    SemanticMemory,
    SessionContext,
    estimate_tokens,
    new_id,
    now_iso,
)
from memory.session import build_session_context, resolve_query
from memory.store import MemoryStore


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _message_id(user_id: str, session_id: str, turn_id: int, role: str, content: str) -> str:
    return "msg_" + _digest(f"{user_id}|{session_id}|{turn_id}|{role}|{content}")[:24]


def _canonical_company(name: str) -> str:
    for canonical, aliases in COMPANY_ALIASES.items():
        if name in aliases or canonical in name:
            return canonical
    return name


@dataclass
class RecallSelection:
    theme_scores: list = field(default_factory=list)
    memory_scores: list = field(default_factory=list)
    episodes: list[Episode] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    candidate_counts: dict[str, int] = field(default_factory=dict)
    levels: list[str] = field(default_factory=list)
    expanded: list[dict[str, str]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    embedding_calls: int = 0
    theme_names: set[str] = field(default_factory=set)


class MemoryService:
    """绑定 user_id 的记忆服务；session_id 只由宿主传入，模型不能伪造身份。"""

    def __init__(
        self,
        store: MemoryStore,
        user_id: str,
        *,
        embedder=None,
        llm=None,
        use_embeddings: bool = True,
        window_turns: int = 6,
        max_themes: int = 3,
        max_semantics: int = 6,
        max_episodes: int = 3,
        max_messages: int = 4,
        max_context_tokens: int = 1200,
        max_extra_llm_calls: int = 1,
        default_session: str | None = None,
    ):
        if not user_id or not str(user_id).strip():
            raise ValueError("user_id 必须由宿主绑定")
        self.store = store
        self.user_id = str(user_id)
        self.embedder = embedder
        self.llm = llm
        self.use_embeddings = use_embeddings
        self.embedding = EmbeddingRuntime(embedder if use_embeddings else None)
        self.window_turns = window_turns
        self.max_themes = max_themes
        self.max_semantics = max_semantics
        self.max_episodes = max_episodes
        self.max_messages = max_messages
        self.max_context_tokens = max_context_tokens
        self.max_extra_llm_calls = max_extra_llm_calls
        self.default_session = default_session
        self.evolution = MemoryEvolution(store)

    @classmethod
    def from_settings(
        cls,
        settings,
        user_id: str,
        *,
        embedder=None,
        llm=None,
        default_session: str | None = None,
    ) -> MemoryService:
        from llm.client import ChatClient
        from rag.embedding.api import ApiEmbedder

        if embedder is None and settings.memory_use_embeddings and settings.has_embedding_key:
            try:
                embedder = ApiEmbedder(settings)
            except Exception:
                embedder = None
        if llm is None and settings.api_key:
            try:
                llm = ChatClient(settings.llm_base_url, settings.api_key, settings.llm_model)
            except Exception:
                llm = None
        store = MemoryStore(settings.memory_db_path)
        return cls(
            store,
            user_id,
            embedder=embedder,
            llm=llm,
            use_embeddings=settings.memory_use_embeddings,
            window_turns=settings.memory_window_turns,
            max_themes=settings.memory_max_themes,
            max_semantics=settings.memory_max_semantics,
            max_episodes=settings.memory_max_episodes,
            max_messages=settings.memory_max_messages,
            max_context_tokens=settings.memory_max_context_tokens,
            max_extra_llm_calls=settings.memory_max_extra_llm_calls,
            default_session=default_session,
        )

    def close(self) -> None:
        self.store.close()

    # ---- public compatibility port ----------------------------------------
    def recall(self, query: str, session_id: str | None = None) -> str:
        """MemoryPort 兼容：只提供上下文提示，不作为财报证据。"""
        res = self.resolve(
            query, session_id=session_id or self.default_session, store_trace=False,
            allow_direct=False,
        )
        ctx = res.memory_context
        if ctx is None:
            return ""
        from memory.hierarchy import context_text

        return context_text(ctx)[:600]

    def remember(self, query: str, answer: str) -> None:
        """兼容旧端口：不把回答提升为财务事实，只存原始消息。"""
        sid = self.default_session or "default"
        self.store.ensure_session(self.user_id, sid)
        turn = self.store.next_turn_id(self.user_id, sid)
        for role, content in (("user", query), ("assistant", answer)):
            self.store.add_message(
                Message(
                    _message_id(self.user_id, sid, turn, role, content),
                    self.user_id,
                    sid,
                    turn,
                    role,
                    content,
                    now_iso(),
                    {"source": "memory_port"},
                )
            )

    # ---- preference helpers -----------------------------------------------
    def _preference_maps(
        self, memories: list[SemanticMemory], companies: list[str]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        memories = [
            m for m in memories if not m.applicable_scope.get("companies")
            or set(m.applicable_scope["companies"]) == set(companies)
        ]
        # 同名偏好优先使用公司专属值，不影响全局默认。
        specific = {m.key for m in memories if m.applicable_scope.get("companies")}
        memories = [m for m in memories if m.key not in specific
                    or m.applicable_scope.get("companies")]
        report = [m for m in memories if m.category == "preference" and m.key == "report_scope"]
        report.sort(key=lambda m: m.updated_at)
        focus = [
            m
            for m in memories
            if m.category == "research_interest" and m.key == "focus" and m.status == "active"
        ]
        outputs = [m for m in memories if m.category == "output_preference"]
        notes = [m for m in memories if m.category == "preference" and m.key != "report_scope"]
        raw: dict[str, Any] = {
            "focus": [
                {"memory_id": m.memory_id, "value": m.value, "updated_at": m.updated_at}
                for m in focus
            ],
            "output": [{"memory_id": m.memory_id, "key": m.key, "value": m.value} for m in outputs],
            "notes": [
                {
                    "memory_id": m.memory_id,
                    "key": m.key,
                    "value": m.value,
                    "updated_at": m.updated_at,
                }
                for m in notes
            ],
        }
        public: dict[str, Any] = {}
        if report:
            m = report[-1]
            raw["report_scope"] = {"memory_id": m.memory_id, "value": m.value}
            public["report_scope"] = m.value
            public["report_scope_code"] = "consolidated" if m.value == "合并" else "parent"
        if focus:
            public["focus"] = [m.value for m in focus]
        if outputs:
            public["output"] = {m.key: m.value for m in outputs}
        return raw, public

    def _link_semantic_themes(self, memory: SemanticMemory) -> list[str]:
        names = []
        for kind, name, desc in semantic_theme_specs(memory):
            theme = self.store.ensure_theme(self.user_id, kind, name, desc)
            self.store.link_semantic_theme(memory.memory_id, theme.theme_id)
            names.append(name)
        return names

    def _link_episode_themes(self, episode: Episode) -> None:
        for kind, name, desc in episode_theme_specs(episode):
            theme = self.store.ensure_theme(self.user_id, kind, name, desc)
            self.store.link_episode_theme(episode.episode_id, theme.theme_id)

    # ---- turn resolution --------------------------------------------------
    def resolve(
        self,
        query: str,
        *,
        session_id: str | None = None,
        turn_id: int | None = None,
        allow_direct: bool = True,
        store_trace: bool = True,
    ) -> MemoryResolution:
        start = perf_counter()
        embed_start = self.embedding.calls
        session_id = session_id or self.default_session or "default"
        self.store.ensure_session(self.user_id, session_id)
        if turn_id is None:
            turn_id = self.store.next_turn_id(self.user_id, session_id)
        trace = MemoryTrace(query=query, turn_id=turn_id)
        try:
            if allow_direct:
                directive = extract_directives(query)
                if directive.action == "none" and self._looks_like_unknown_directive(query):
                    # 只对明确的长期偏好线索做一次受限 LLM 提案，绝不由模型写身份或事实。
                    if self.llm is not None and self.max_extra_llm_calls > 0:
                        from memory.extractor import llm_extract_directives

                        directive = llm_extract_directives(query, self.llm)
                if directive.action != "none":
                    return self._handle_directive(
                        query,
                        session_id,
                        turn_id,
                        directive,
                        trace,
                        start,
                        embed_start,
                        store_trace,
                    )
                direct = self._direct_memory_answer(query)
                if direct:
                    return self._direct_memory_response(
                        query, session_id, turn_id, direct, trace, start, store_trace, embed_start
                    )

            recent = self.store.recent_messages(
                self.user_id, session_id, limit=self.window_turns * 2
            )
            # 旧的管理指令及偏好/历史列表快照不得作为研究上下文再次注入。
            recent = [m for m in recent if not (
                m.metadata.get("directive") or m.metadata.get("direct_memory_query")
            )]
            session_episodes = self.store.episodes(
                self.user_id, session_id, limit=self.window_turns
            )
            ctx = build_session_context(
                recent,
                latest_episode=session_episodes[0] if session_episodes else None,
                recent_episodes=session_episodes,
                window_turns=self.window_turns,
            )
            active = self.store.semantics(self.user_id, status="active")
            override = self.store.session_overrides(self.user_id, session_id)
            parsed = parse_query(query)
            history_cue = bool(re.search(r"继续|上次|之前|以前|先前|历史|前面|刚才", query))
            selection: RecallSelection | None = None
            if history_cue:
                selection = self._hierarchical_recall(query, ctx, active, parsed)
                if selection.episodes:
                    # 同一研究事件整体恢复，禁止把另一家公司当前会话的字段拼进来。
                    top = selection.episodes[0]
                    ctx = build_session_context(
                        self.store.episode_messages(self.user_id, top.episode_id),
                        latest_episode=top, recent_episodes=selection.episodes,
                        window_turns=self.window_turns,
                    )
                elif parsed.companies:
                    ctx = SessionContext()
            companies = list(parsed.companies) or (
                ctx.current_companies if parsed.is_followup else []
            )
            prefmap, public_prefs = self._preference_maps(active, companies)
            one_shot = override.get("next_report_scope") if is_financial_question(query) or (
                parsed.is_followup and companies
            ) else None
            if one_shot:
                override["report_scope"] = one_shot
            if re.search(r"[这那]两年", query) and not parsed.periods:
                sources = selection.episodes if selection else session_episodes
                ctx.current_periods = list(dict.fromkeys(
                    year for e in sources
                    if set(e.companies) == set(companies)
                    and (not ctx.current_scope or ctx.current_scope in e.scope)
                    and (not ctx.current_metrics or set(e.metrics) & set(ctx.current_metrics))
                    for year in e.periods
                ))[:2]
            resolution = resolve_query(
                query,
                ctx,
                preferences=prefmap,
                session_override=override,
                history_used=bool(selection and selection.episodes),
            )
            if one_shot and allow_direct and not resolution.needs_clarification:
                self.store.clear_session_override(self.user_id, session_id, "next_report_scope")
                if not parsed.scope:
                    resolution.preferences_applied.append(
                        {"key": "report_scope", "value": one_shot, "source": "once"}
                    )
            public_ctx, memory_ids, applied = self._compose_context(
                ctx, resolution, selection, public_prefs, prefmap, query, history_cue
            )
            trace = self._finish_trace(
                trace,
                query,
                session_id,
                turn_id,
                ctx,
                resolution,
                selection,
                public_ctx,
                memory_ids,
                applied,
                start,
                embed_start,
            )
            if store_trace:
                trace.trace_id = trace.trace_id or new_id("tr")
                self.store.add_trace(
                    self.user_id, session_id, query, trace.to_dict(), trace_id=trace.trace_id
                )
            if memory_ids:
                self.store.touch_semantic(self.user_id, memory_ids)
            return MemoryResolution(
                original_query=query,
                resolved_query=resolution.resolved_query,
                is_followup=resolution.is_followup,
                inherited_fields=resolution.inherited_fields,
                overridden_fields=resolution.overridden_fields,
                needs_clarification=resolution.needs_clarification,
                clarification=resolution.clarification,
                memory_context=public_ctx,
                memory_trace=trace,
                resolved_session_context=public_ctx.session_context,
                preferences_applied=applied,
                turn_id=turn_id,
            )
        except Exception as exc:  # 记忆异常不能拖垮 Agent，降级为原问题并记录原因。
            trace.degraded = True
            trace.degraded_reason = type(exc).__name__
            trace.stop_reason = "memory_unavailable"
            trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
            return MemoryResolution(
                original_query=query,
                resolved_query=query,
                memory_trace=trace,
                turn_id=turn_id,
            )

    def _looks_like_unknown_directive(self, query: str) -> bool:
        return bool(re.search(r"以后|今后|默认|习惯|偏好|记住|关注|忘掉|忘记", query))

    def _finish_trace(
        self,
        trace: MemoryTrace,
        query: str,
        session_id: str,
        turn_id: int,
        ctx: SessionContext,
        resolution,
        selection: RecallSelection | None,
        public_ctx: MemoryContext,
        memory_ids: list[str],
        applied: list[dict[str, Any]],
        start: float,
        embed_start: int,
    ) -> MemoryTrace:
        trace.trace_id = trace.trace_id or new_id("tr")
        trace.resolved_query = resolution.resolved_query
        trace.is_followup = resolution.is_followup
        trace.memory_ids = memory_ids
        trace.inherited_fields = list(resolution.inherited_fields)
        trace.overridden_fields = list(resolution.overridden_fields)
        if applied:
            trace.used = True
            if "preference" not in trace.levels:
                trace.levels.append("preference")
            for item in applied:
                if item.get("key") not in ("report_scope", "focus"):
                    if f"preference:{item.get('key')}" not in trace.inherited_fields:
                        trace.inherited_fields.append(f"preference:{item.get('key')}")
        if selection is not None:
            trace.used = trace.used or bool(
                selection.memory_scores or selection.episodes or selection.messages
            )
            trace.levels.extend(x for x in selection.levels if x not in trace.levels)
            trace.candidate_counts.update(selection.candidate_counts)
            trace.expanded.extend(selection.expanded)
            trace.conflicts.extend(selection.conflicts)
            trace.degraded = trace.degraded or selection.degraded
            if selection.degraded:
                trace.degraded_reason = trace.degraded_reason or "embedding_unavailable"
        if resolution.inherited_fields and "session" not in trace.levels and selection is None:
            trace.levels.append("session")
        if resolution.inherited_fields or memory_ids:
            trace.used = True
        if resolution.needs_clarification:
            trace.stop_reason = "clarification"
            if "company" not in trace.candidate_counts:
                trace.candidate_counts["company_candidates"] = len(ctx.company_candidates)
            if len(ctx.company_candidates) > 1:
                trace.conflicts.append(
                    {"field": "company", "candidates": list(ctx.company_candidates)}
                )
            trace.used = True
        elif selection is not None and selection.episodes:
            trace.stop_reason = "history_episode_selected"
        elif memory_ids or applied:
            trace.stop_reason = "memory_context_sufficient"
        elif resolution.is_followup:
            trace.stop_reason = "session_context_sufficient"
        else:
            trace.stop_reason = "independent_no_deep_recall"
        trace.context_tokens = estimate_tokens(json.dumps(public_ctx.to_dict(), ensure_ascii=False))
        trace.embedding_calls = self.embedding.calls - embed_start
        trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
        return trace

    def _compose_context(
        self,
        ctx: SessionContext,
        resolution,
        selection: RecallSelection | None,
        public_prefs: dict[str, Any],
        prefmap: dict[str, Any],
        query: str,
        history_cue: bool,
    ) -> tuple[MemoryContext, list[str], list[dict[str, Any]]]:
        sc = ctx.to_dict()
        fields = resolution.fields or {}
        for key, target in (
            ("companies", "current_companies"),
            ("periods", "current_periods"),
            ("metrics", "current_metrics"),
            ("dimensions", "current_dimensions"),
        ):
            if fields.get(key):
                sc[target] = list(fields[key])
        if fields.get("scope"):
            sc["current_scope"] = fields["scope"]
        # 最近消息保留最近窗口，但控制摘要长度，预算仍由后续裁剪保证。
        sc["recent_messages"] = [
            {"role": m["role"], "content": m["content"][:160]}
            for m in ctx.recent_messages[-min(6, len(ctx.recent_messages)) :]
        ]
        applied = list(resolution.preferences_applied)
        applied_ids = [p.get("memory_id") for p in applied if p.get("memory_id")]
        applied_ids += [
            p.get("memory_id") for p in public_prefs.get("focus_items", []) if p.get("memory_id")
        ]
        # focus 的公开值用列表，memory id 从 raw 提取。
        focus_ids = [p["memory_id"] for p in prefmap.get("focus", []) if p.get("memory_id")]
        output_ids = [p["memory_id"] for p in prefmap.get("output", []) if p.get("memory_id")]
        note_ids = [p["memory_id"] for p in prefmap.get("notes", []) if p.get("memory_id")]
        all_pref_ids = list(dict.fromkeys(applied_ids + focus_ids + output_ids + note_ids))
        selected_ids = [s.memory.memory_id for s in (selection.memory_scores if selection else [])]
        memory_ids = list(dict.fromkeys(selected_ids + all_pref_ids))
        episodes = [e.to_dict() for e in (selection.episodes if selection else [])]
        messages = [m.to_dict() for m in (selection.messages if selection else [])]
        previous = None
        if selection and selection.episodes:
            e = selection.episodes[0]
            previous = {
                "companies": list(e.companies),
                "periods": list(e.periods),
                "dimensions": list(e.dimensions),
                "metrics": list(e.metrics),
                "summary": e.summary,
            }
        elif ctx.current_companies or ctx.current_dimensions or ctx.current_metrics:
            previous = {
                "companies": list(ctx.current_companies),
                "periods": list(ctx.current_periods),
                "dimensions": list(ctx.current_dimensions),
                "metrics": list(ctx.current_metrics),
            }
        research_context: dict[str, Any] = {
            "history_used": bool(selection and selection.episodes),
            "previous": previous,
            "themes": [
                {
                    "theme_id": t.theme.theme_id,
                    "name": t.theme.name,
                    "kind": t.theme.kind,
                    "score": round(t.score, 3),
                }
                for t in (selection.theme_scores if selection else [])
            ],
        }
        context = MemoryContext(
            session_context=sc,
            preferences=public_prefs,
            research_context=research_context,
            memory_ids=memory_ids,
            episodes=episodes,
            messages=messages,
        )
        context = self._fit_context(context)
        return context, context.memory_ids, applied

    def _fit_context(self, context: MemoryContext) -> MemoryContext:
        """按估算预算硬裁剪：先 Message/Episode，再研究背景，最后才裁剪偏好。

        正常规模下 report_scope/focus/output 完整保留；只有偏好条目本身大到撑爆预算时，
        才从尾部丢弃偏好，保证最终序列化上下文（按项目保守估算）不超过配置上限。
        """

        def size() -> int:
            return estimate_tokens(json.dumps(context.to_dict(), ensure_ascii=False))

        while size() > self.max_context_tokens and context.messages:
            context.messages.pop()
        while size() > self.max_context_tokens and context.episodes:
            context.episodes.pop()
        guard = 0
        while size() > self.max_context_tokens and guard < 500:
            guard += 1
            rc = context.research_context
            if rc.get("themes"):
                rc["themes"] = rc["themes"][:1] if len(rc["themes"]) > 1 else []
                continue
            if context.session_context.get("recent_messages"):
                recent = context.session_context["recent_messages"]
                context.session_context["recent_messages"] = (
                    recent[-1:] if len(recent) > 1 else []
                )
                continue
            if rc.get("previous"):
                rc["previous"] = None
                continue
            # memory ids 只是可观测索引，不应挤掉真正要注入的偏好；先缩它。
            if context.memory_ids:
                context.memory_ids = (
                    context.memory_ids[:1] if len(context.memory_ids) > 1 else []
                )
                continue
            prefs = context.preferences
            focus = prefs.get("focus")
            if isinstance(focus, list) and focus:
                focus.pop()
                if not focus:
                    prefs.pop("focus", None)
                continue
            output = prefs.get("output")
            if isinstance(output, dict) and output:
                output.pop(next(reversed(output)))
                continue
            if "report_scope_code" in prefs:
                prefs.pop("report_scope_code", None)
                continue
            if "report_scope" in prefs:
                prefs.pop("report_scope", None)
                continue
            # 偏好已全部让位；继续压缩 session 字段、memory ids 与研究背景。
            sc = context.session_context
            for key in ("company_candidates", "recent_messages"):
                if sc.get(key):
                    sc[key] = []
                    break
            else:
                trimmed = False
                for key in ("current_document_ids", "current_dimensions",
                            "current_metrics", "current_periods", "current_companies"):
                    if sc.get(key):
                        sc[key] = []
                        trimmed = True
                        break
                if trimmed:
                    continue
                if sc.get("current_scope"):
                    sc["current_scope"] = ""
                    continue
                if sc.get("pending_clarification"):
                    sc["pending_clarification"] = ""
                    continue
                if context.research_context:
                    context.research_context = {}
                    continue
                break
        if size() > self.max_context_tokens:
            # 极端兜底：只保留最小可用上下文，保证硬上限。
            context.session_context = {
                "current_companies": context.session_context.get("current_companies", [])[:1],
                "current_periods": context.session_context.get("current_periods", [])[:1],
                "current_metrics": context.session_context.get("current_metrics", [])[:1],
                "current_dimensions": [],
                "current_scope": context.session_context.get("current_scope", ""),
                "current_document_ids": [],
                "pending_clarification": "",
                "recent_messages": [],
                "company_candidates": [],
            }
            context.preferences = {
                "report_scope": context.preferences["report_scope"]
            } if context.preferences.get("report_scope") else {}
            context.research_context = {"history_used": False, "previous": None, "themes": []}
            context.episodes = []
            context.messages = []
            context.memory_ids = []
        return context

    def _hierarchical_recall(
        self,
        query: str,
        ctx: SessionContext,
        active: list[SemanticMemory],
        parsed,
    ) -> RecallSelection:
        """Theme → Semantic → (按需) Episode → (按需) Message 的自上而下召回。"""
        start_calls = self.embedding.calls
        selection = RecallSelection()
        themes = self.store.themes(self.user_id)
        q_vecs, _ = self.embedding.vectors([query])
        q_vec = q_vecs.get(query)
        degraded = self.embedding.available and q_vec is None
        active_by_id = {m.memory_id: m for m in active}
        memories_by_theme: dict[str, list[SemanticMemory]] = {}
        for theme in themes:
            linked = [
                active_by_id[mid]
                for mid in self.store.theme_memory_ids(self.user_id, theme.theme_id)
                if mid in active_by_id
            ]
            if linked:
                memories_by_theme[theme.theme_id] = linked
        theme_scores = rank_themes(
            themes,
            query,
            q_vec,
            memories_by_theme=memories_by_theme,
            limit=self.max_themes,
        )
        selection.theme_scores = theme_scores
        selection.theme_names = {t.theme.name for t in theme_scores}
        selection.candidate_counts["themes"] = len(themes)
        selection.levels.append("theme")
        if theme_scores:
            selection.expanded.append(
                {"level": "theme", "reason": f"top {len(theme_scores)} 个主题候选"}
            )
        candidate_ids: list[str] = []
        for ts in theme_scores:
            candidate_ids += self.store.theme_memory_ids(self.user_id, ts.theme.theme_id)
        candidate_memories = [
            active_by_id[mid]
            for mid in dict.fromkeys(candidate_ids)
            if mid in active_by_id
            and active_by_id[mid].category not in ("preference", "output_preference")
        ]
        if not candidate_memories and not theme_scores:
            candidate_memories = [
                m for m in active if m.category not in ("preference", "output_preference")
            ]
        memory_themes: dict[str, set[str]] = {}
        for mid in dict.fromkeys(candidate_ids):
            memory_themes[mid] = {t.name for t in self.store.semantic_themes(self.user_id, mid)}
        memory_scores = rank_semantics(
            query,
            candidate_memories,
            q_vec,
            theme_names=selection.theme_names,
            memory_themes=memory_themes,
            limit=self.max_semantics,
            degraded=degraded,
        )
        selection.memory_scores = memory_scores
        selection.candidate_counts["semantics"] = len(candidate_memories)
        selection.levels.append("semantic")
        if memory_scores:
            selection.expanded.append(
                {"level": "semantic", "reason": f"召回 {len(memory_scores)} 条原子记忆"}
            )
        # 需要展开 Episode：历史线索 / 选中历史或待办记忆 / 用户明确引用之前事件。
        history_cue = bool(re.search(r"继续|上次|之前|以前|先前|历史|前面|刚才", query))
        episode_ids: list[str] = []
        for ms in memory_scores:
            if ms.memory.category in ("research_history", "pending_context"):
                episode_ids.extend(ms.memory.source_episode_ids)
        for ts in theme_scores:
            episode_ids.extend(self.store.theme_episode_ids(self.user_id, ts.theme.theme_id))
        if history_cue and not episode_ids:
            episode_ids = [e.episode_id for e in self.store.episodes(self.user_id, limit=8)]
        episodes = [
            e
            for e in (self.store.episode(self.user_id, eid) for eid in dict.fromkeys(episode_ids))
            if e
        ]
        if parsed.companies:
            episodes = [e for e in episodes if set(parsed.companies) == set(e.companies)]
        if episodes:

            def ep_score(e: Episode) -> float:
                score = 0.0
                if parsed.companies and set(parsed.companies) & set(e.companies):
                    score += 2.0
                if parsed.periods and set(parsed.periods) & set(e.periods):
                    score += 1.0
                terms = set(parsed.metrics) | set(parsed.dimensions)
                score += len(terms & (set(e.metrics) | set(e.dimensions))) * 0.8
                score += (
                    len(
                        selection.theme_names
                        & {t.name for t in self.store.episode_themes(self.user_id, e.episode_id)}
                    )
                    * 0.5
                )
                return score

            episodes.sort(key=lambda e: (ep_score(e), e.updated_at), reverse=True)
            episodes = episodes[: self.max_episodes]
            selection.episodes = episodes
            selection.candidate_counts["episodes"] = len(episodes)
            selection.levels.append("episode")
            selection.expanded.append(
                {"level": "episode", "reason": "历史引用或当前字段不足，展开研究事件"}
            )
        # 只有明确引用具体对话/原文时才展开 Message。
        message_cue = bool(re.search(r"具体|原话|原文|说过|聊过|对话|聊天|哪句|怎么说的", query))
        if message_cue and selection.episodes:
            messages = self.store.episode_messages(self.user_id, selection.episodes[0].episode_id)[
                -self.max_messages :
            ]
            selection.messages = messages
            selection.candidate_counts["messages"] = len(messages)
            selection.levels.append("message")
            selection.expanded.append({"level": "message", "reason": "用户要求查看之前的具体对话"})
        companies_seen: dict[str, int] = {}
        for e in selection.episodes:
            for c in e.companies:
                companies_seen[c] = companies_seen.get(c, 0) + 1
        if len(companies_seen) > 1 and parsed.pronoun and not parsed.companies:
            selection.conflicts.append({"field": "company", "candidates": list(companies_seen)})
        selection.degraded = degraded
        selection.embedding_calls = self.embedding.calls - start_calls
        return selection

    # ---- direct directives and memory queries ----------------------------
    def _direct_memory_answer(self, query: str) -> str:
        if (
            re.search(
                r"(?:之前|以前|上次|历史).{0,8}(?:研究|做|看)(?:过|了)"
                r"(?:什么|哪些|啥|哪家公司|哪些公司|什么公司)",
                query,
            )
            or "研究历史" in query
            or "研究过哪些" in query
        ):
            eps = self.store.episodes(self.user_id, limit=8)
            if not eps:
                return "目前还没有历史研究记录。"
            rows = []
            for e in eps:
                topic = "、".join(dict.fromkeys([*e.dimensions, *e.metrics])) or "研究"
                rows.append(
                    f"{'、'.join(e.companies) or '未指定公司'}"
                    f"{('（' + '、'.join(e.periods) + '）') if e.periods else ''}：{topic}"
                )
            return "你之前研究过：" + "；".join(dict.fromkeys(rows)) + "。"
        if re.search(
            r"(?:我的|保存的|记得的|有哪些|查看).{0,4}(?:偏好|兴趣|记忆)|你记得我什么|记忆列表",
            query,
        ):
            active = self.store.semantics(self.user_id, status="active")
            parts = []
            for m in active:
                if m.category in ("preference", "research_interest", "output_preference"):
                    parts.append(f"{m.key}={m.value}")
            if not parts:
                return "目前没有保存的长期偏好。"
            return "当前保存的长期偏好：" + "；".join(parts) + "。"
        return ""

    def _direct_memory_response(
        self,
        query: str,
        session_id: str,
        turn_id: int,
        answer: str,
        trace: MemoryTrace,
        start: float,
        store_trace: bool,
        embed_start: int,
    ) -> MemoryResolution:
        user_mid = _message_id(self.user_id, session_id, turn_id, "user", query)
        assist_mid = _message_id(self.user_id, session_id, turn_id, "assistant", answer)
        self.store.add_message(
            Message(
                user_mid,
                self.user_id,
                session_id,
                turn_id,
                "user",
                query,
                now_iso(),
                {"resolved_query": query, "direct_memory_query": True},
            )
        )
        self.store.add_message(
            Message(
                assist_mid,
                self.user_id,
                session_id,
                turn_id,
                "assistant",
                answer,
                now_iso(),
                {"direct_memory_query": True},
            )
        )
        trace.used = True
        trace.levels = ["semantic", "episode"]
        trace.stop_reason = "direct_memory_query"
        trace.resolved_query = query
        trace.context_tokens = estimate_tokens(answer)
        trace.embedding_calls = self.embedding.calls - embed_start
        trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
        if store_trace:
            trace.trace_id = new_id("tr")
            self.store.add_trace(
                self.user_id, session_id, query, trace.to_dict(), trace_id=trace.trace_id
            )
        return MemoryResolution(
            query,
            query,
            memory_trace=trace,
            handled_direct=True,
            direct_answer=answer,
            turn_id=turn_id,
        )

    def _handle_directive(
        self,
        query: str,
        session_id: str,
        turn_id: int,
        directive: Directive,
        trace: MemoryTrace,
        start: float,
        embed_start: int,
        store_trace: bool,
    ) -> MemoryResolution:
        user_mid = _message_id(self.user_id, session_id, turn_id, "user", query)
        ops: list[dict[str, Any]] = []
        memory_ids: list[str] = []
        response = directive.response
        if directive.action == "remember":
            values = [p.value for p in directive.memories]
            vectors, _ = self.embedding.vectors(values) if values else ({}, 0)
            for proposal in directive.memories:
                scope = {}
                companies = companies_in(query)
                if companies:
                    scope["companies"] = companies
                result = self.evolution.add_proposal(
                    self.user_id,
                    proposal,
                    source_message_ids=(user_mid,),
                    source_type="user_explicit",
                    embedding=vectors.get(proposal.value),
                    applicable_scope=scope,
                    explicit=True,
                )
                ops.extend(result.operations)
                for memory in result.memories:
                    self._link_semantic_themes(memory)
                    if memory.status == "active":
                        memory_ids.append(memory.memory_id)
            if ops and all(o["op"] == "NOOP" for o in ops):
                response = "这些偏好我已经记住了，无需重复保存。"
            elif ops:
                values = "；".join(
                    dict.fromkeys(
                        o.get("value", "")
                        for o in ops
                        if o.get("op") in ("ADD", "UPDATE", "MERGE", "REACTIVATE")
                        and o.get("value")
                    )
                )
                response = "已记住：" + values + "。"
        elif directive.action == "override":
            for key, value in directive.overrides.items():
                session = bool(re.search("会话|对话", query))
                stored_key = key if session else "next_report_scope"
                self.store.set_session_override(self.user_id, session_id, stored_key, value)
                ops.append({"op": "OVERRIDE", "key": key, "value": value,
                            "scope": "session" if session else "once"})
            response = directive.response or "已设置本次会话偏好。"
        elif directive.action == "forget":
            if directive.forget_all:
                counts = self.store.clear_user(self.user_id)
                ops.append({"op": "DELETE_ALL", "counts": counts})
                response = "已删除你的全部记忆数据。"
            else:
                target = directive.forget_text
                if target in ("研究历史", "研究记录", "历史研究记录", "全部研究历史"):
                    ids = [e.episode_id for e in self.store.episodes(self.user_id, limit=-1)]
                    count = self.store.delete_research(self.user_id, ids)
                    ops.append({"op": "DELETE_HISTORY", "count": count})
                else:
                    matched = [
                        m for m in self.store.semantics(self.user_id, status="active")
                        if self._forget_matches(m, target)
                    ]
                    for memory in matched:
                        result = self.evolution.delete(self.user_id, memory.memory_id)
                        ops.extend(result.operations)
                        memory_ids.append(memory.memory_id)
                    count = len(matched)
                response = (
                    f"已删除 {count} 条相关记忆。" if count
                    else "没有找到明确匹配的记忆，未删除任何内容。"
                )
        elif directive.action == "reject":
            response = directive.response or "这条内容不能写入记忆。"
        trace.used = bool(ops or memory_ids)
        trace.levels = ["memory_command"]
        trace.stop_reason = f"directive_{directive.action}"
        trace.writes = ops
        trace.resolved_query = query
        trace.memory_ids = list(dict.fromkeys(memory_ids))
        trace.context_tokens = estimate_tokens(response)
        trace.embedding_calls = self.embedding.calls - embed_start
        trace.extra_llm_calls = int(directive.used_llm)
        trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
        assist_mid = _message_id(self.user_id, session_id, turn_id, "assistant", response)
        self.store.add_message(
            Message(
                user_mid,
                self.user_id,
                session_id,
                turn_id,
                "user",
                query,
                now_iso(),
                {"directive": directive.action},
            )
        )
        self.store.add_message(
            Message(
                assist_mid,
                self.user_id,
                session_id,
                turn_id,
                "assistant",
                response,
                now_iso(),
                {"directive": directive.action},
            )
        )
        if store_trace:
            trace.trace_id = new_id("tr")
            self.store.add_trace(
                self.user_id, session_id, query, trace.to_dict(), trace_id=trace.trace_id
            )
        return MemoryResolution(
            original_query=query,
            resolved_query=query,
            memory_trace=trace,
            handled_direct=True,
            direct_answer=response,
            turn_id=turn_id,
        )

    def _forget_matches(self, memory: SemanticMemory, text: str) -> bool:
        if memory.category not in ("preference", "output_preference", "research_interest"):
            return False
        if text in ("偏好", "全部偏好", "所有偏好", "长期偏好"):
            return True
        scoped = memory.applicable_scope.get("companies", [])
        if set(companies_in(text)) != set(scoped):
            return False
        for company in scoped:
            text = text.removeprefix(company).removeprefix("的")
        target = re.sub(r"(?:的)?(?:偏好|记忆|设置|习惯|兴趣)$", "", text)
        if memory.key == "report_scope":
            return target in ("报表口径", "口径", memory.value, memory.value + "报表",
                              memory.value + "口径")
        if memory.category == "output_preference":
            keywords = {"table": "表格", "conclusion_first": "结论",
                        "citations": "引用", "concise": "简洁", "no_long_report": "长报告"}
            return target == keywords.get(memory.value)
        return target == memory.value

    # ---- post-answer writing ---------------------------------------------
    def record_turn(
        self,
        query: str,
        resolved_query: str,
        result,
        *,
        session_id: str | None = None,
        turn_id: int | None = None,
        resolution: MemoryResolution | None = None,
    ) -> dict[str, Any]:
        """在回答校验后写入消息、研究事件、主题及历史/未完成语义记忆。"""
        session_id = session_id or self.default_session or "default"
        self.store.ensure_session(self.user_id, session_id)
        if turn_id is None:
            turn_id = (
                resolution.turn_id
                if resolution and resolution.turn_id is not None
                else self.store.next_turn_id(self.user_id, session_id)
            )
        now = now_iso()
        user_mid = _message_id(self.user_id, session_id, turn_id, "user", query)
        answer = getattr(result, "answer", "")
        status = getattr(result, "status", "")
        assistant_mid = _message_id(self.user_id, session_id, turn_id, "assistant", answer)
        self.store.add_message(
            Message(
                user_mid,
                self.user_id,
                session_id,
                turn_id,
                "user",
                query,
                now,
                {"resolved_query": resolved_query},
            )
        )
        self.store.add_message(
            Message(
                assistant_mid,
                self.user_id,
                session_id,
                turn_id,
                "assistant",
                answer,
                now,
                {"status": status},
            )
        )
        writes: list[dict[str, Any]] = []
        fields = self._episode_fields(result, resolved_query)
        if (re.search("这次|本次|这一次|此次", query) and parse_query(query).scope) or (
            resolution and any(p.get("source") == "once" for p in resolution.preferences_applied)
        ):
            # 原问和执行问题保留真实口径，不把单次限定变成下一轮的默认值。
            fields["scope"] = []
        start_embed = self.embedding.calls
        if (
            fields["intent"] == "chat"
            and not fields["companies"]
            and not fields["metrics"]
            and not fields["dimensions"]
        ):
            if resolution and resolution.memory_trace:
                resolution.memory_trace.writes = writes
            return {"episode_id": None, "writes": writes, "message_ids": [user_mid, assistant_mid]}
        topic_text = "、".join(dict.fromkeys([*fields["dimensions"], *fields["metrics"]])) or "研究"
        summary = (
            f"{'、'.join(fields['companies']) or '未指定公司'}"
            f"{('（' + '、'.join(fields['periods']) + '）') if fields['periods'] else ''}"
            f"{topic_text}；状态：{status}"
        )
        dedupe = _digest(f"{self.user_id}|{session_id}|{turn_id}|{query}|{resolved_query}")
        episode_id = "ep_" + dedupe
        episode = Episode(
            episode_id=episode_id,
            user_id=self.user_id,
            session_id=session_id,
            companies=tuple(fields["companies"]),
            periods=tuple(fields["periods"]),
            metrics=tuple(fields["metrics"]),
            dimensions=tuple(fields["dimensions"]),
            scope=tuple(fields["scope"]),
            document_ids=tuple(fields["document_ids"]),
            intent=fields["intent"],
            research_status=str(status),
            summary=summary,
            source_message_ids=(user_mid, assistant_mid),
            created_at=now,
            updated_at=now,
            dedupe_key=f"{session_id}|{turn_id}|{dedupe}",
        )
        saved = self.store.save_episode(episode)
        if saved:
            self._link_episode_themes(episode)
        writes.append({"op": "EPISODE_ADD" if saved else "EPISODE_NOOP", "episode_id": episode_id})
        # 历史研究背景是低置信、只用于研究恢复的语义条目，绝不包含财务结论。
        history_prop = MemoryProposal("research_history", "history", summary, 0.5, 0.9)
        history = self.evolution.add_proposal(
            self.user_id,
            history_prop,
            source_message_ids=(user_mid, assistant_mid),
            source_episode_ids=(episode_id,),
            source_type="episode",
            applicable_scope={
                "companies": fields["companies"],
                "periods": fields["periods"],
                "metrics": fields["metrics"],
                "dimensions": fields["dimensions"],
                "scope": fields["scope"],
            },
            explicit=False,
            dedupe_extra=episode_id,
        )
        writes.extend(history.operations)
        for memory in history.memories:
            self._link_semantic_themes(memory)
        if fields["intent"] in ("analysis", "fact", "calculation") and status in (
            "partial",
            "insufficient",
            "error",
            "clarify",
            "missing_documents",
        ):
            pending = MemoryProposal(
                "pending_context", "pending", f"{summary}（待补充）", 0.65, 0.85
            )
            pending_result = self.evolution.add_proposal(
                self.user_id,
                pending,
                source_message_ids=(user_mid, assistant_mid),
                source_episode_ids=(episode_id,),
                source_type="episode",
                applicable_scope={
                    "companies": fields["companies"],
                    "periods": fields["periods"],
                    "metrics": fields["metrics"],
                    "dimensions": fields["dimensions"],
                },
                explicit=False,
                dedupe_extra=episode_id,
            )
            writes.extend(pending_result.operations)
            for memory in pending_result.memories:
                self._link_semantic_themes(memory)
        if resolution and resolution.memory_trace:
            trace = resolution.memory_trace
            trace.writes = writes
            trace.embedding_calls += self.embedding.calls - start_embed
            trace.trace_id = trace.trace_id or new_id("tr")
            trace.turn_id = turn_id
            self.store.add_trace(
                self.user_id, session_id, query, trace.to_dict(), trace_id=trace.trace_id
            )
        return {
            "episode_id": episode_id,
            "writes": writes,
            "message_ids": [user_mid, assistant_mid],
            "summary": summary,
        }

    def _episode_fields(self, result, resolved_query: str) -> dict[str, Any]:
        decision = getattr(result, "decision", None)
        planning = getattr(result, "planning", None)
        plan = getattr(planning, "plan", None) if planning else None
        parsed = parse_query(resolved_query)
        companies: list[str] = []
        if plan is not None:
            companies += list(getattr(plan, "companies", ()) or ())
        if not companies and decision is not None:
            companies += list(getattr(decision, "companies", ()) or ())
        if not companies:
            companies += list(parsed.companies)
        companies = list(dict.fromkeys(_canonical_company(c) for c in companies))
        periods: list[str] = []
        if plan is not None:
            periods += list(getattr(plan, "periods", ()) or ())
        if not periods and decision is not None:
            periods += list(getattr(decision, "periods", ()) or ())
        raw_periods = periods or list(parsed.periods)
        periods = []
        for raw in raw_periods:
            match = re.search(r"(?:19|20)\d{2}", str(raw))
            value = match.group(0) if match else str(raw)
            if value and value not in periods:
                periods.append(value)
        metrics: list[str] = []
        if plan is not None:
            metrics += list(getattr(plan, "requested_metrics", ()) or ())
        metrics += list(parsed.metrics)
        metrics = list(dict.fromkeys(metrics))[:12]
        dimensions: list[str] = []
        if plan is not None:
            for task in getattr(plan, "tasks", ()) or ():
                dim = getattr(task, "dimension", "")
                if dim and dim not in dimensions:
                    dimensions.append(dim)
        if not dimensions and decision is not None:
            dimensions = list(getattr(decision, "dimensions", ()) or ())
        if not dimensions:
            dimensions = list(parsed.dimensions)
        if not dimensions:
            dimensions = _dimensions_for_metrics(metrics)
        scope = list(dict.fromkeys([parsed.scope] if parsed.scope else []))
        if plan is not None:
            for req in getattr(plan, "evidence_requirements", ()) or ():
                s = getattr(req, "scope", None)
                if s and s not in scope:
                    scope.append(s)
        docs: list[str] = []
        if plan is not None:
            for ids in (getattr(plan, "document_ids", {}) or {}).values():
                docs += list(ids)
        for ref in getattr(result, "citations", ()) or ():
            doc_id = getattr(ref, "doc_id", None)
            if doc_id:
                docs.append(doc_id)
        docs = list(dict.fromkeys(docs))
        intent = getattr(decision, "intent", "chat") if decision is not None else "chat"
        return {
            "companies": companies,
            "periods": periods,
            "metrics": metrics,
            "dimensions": dimensions,
            "scope": scope,
            "document_ids": docs,
            "intent": intent,
        }

    # ---- management / explainability API ---------------------------------
    def list_memories(
        self, *, include_inactive: bool = False, category: str | None = None
    ) -> list[dict]:
        memories = self.store.semantics(
            self.user_id,
            status=None if include_inactive else "active",
            category=category,
        )
        out = []
        for m in memories:
            item = m.to_dict()
            item["themes"] = [
                t.to_dict() for t in self.store.semantic_themes(self.user_id, m.memory_id)
            ]
            item["used_last"] = m.last_accessed_at is not None
            out.append(item)
        return out

    def get_memory(self, memory_id: str) -> dict | None:
        m = self.store.semantic(self.user_id, memory_id)
        if m is None:
            return None
        item = m.to_dict()
        item["themes"] = [t.to_dict() for t in self.store.semantic_themes(self.user_id, memory_id)]
        return item

    def update_memory(self, memory_id: str, value: str) -> dict:
        vectors, _ = self.embedding.vectors([value])
        result = self.evolution.update_value(
            self.user_id, memory_id, value, embedding=vectors.get(value)
        )
        for m in result.memories:
            self._link_semantic_themes(m)
        return result.operations[0]

    def delete_memory(self, memory_id: str) -> bool:
        item = self.store.semantic(self.user_id, memory_id)
        if item and item.category == "research_history" and item.source_episode_ids:
            return bool(self.store.delete_research(self.user_id, list(item.source_episode_ids)))
        self.evolution.delete(self.user_id, memory_id)
        return True

    def clear_session(self, session_id: str) -> dict[str, int]:
        return self.store.clear_session(self.user_id, session_id)

    def clear_user_memories(self) -> dict[str, int]:
        return self.store.clear_user(self.user_id)

    def get_memory_trace(self, trace_id: str | None = None) -> dict | None:
        if trace_id:
            return self.store.trace(self.user_id, trace_id)
        rows = self.store.traces(self.user_id, limit=1)
        return rows[0] if rows else None

    def list_themes(self) -> list[dict]:
        out = []
        for t in self.store.themes(self.user_id):
            item = t.to_dict()
            item["memory_ids"] = self.store.theme_memory_ids(self.user_id, t.theme_id)
            item["episode_ids"] = self.store.theme_episode_ids(self.user_id, t.theme_id)
            out.append(item)
        return out

    def get_theme_sources(self, theme_id: str) -> list[dict]:
        return [m.to_dict() for m in self.store.theme_messages(self.user_id, theme_id)]

    def list_episodes(self, session_id: str | None = None) -> list[dict]:
        return [e.to_dict() for e in self.store.episodes(self.user_id, session_id)]


def _dimensions_for_metrics(metrics: list[str]) -> list[str]:
    from agent.planner.domain import DIMS

    out = []
    for dim, info in DIMS.items():
        if any(m in info["metrics"] for m in metrics) and dim not in out:
            out.append(dim)
    return out
