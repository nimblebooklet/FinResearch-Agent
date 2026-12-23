"""B 组对照：只保留最近 6 轮交互的普通滑动窗口，不使用跨会话长期记忆/层级检索。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from time import perf_counter

from memory.extractor import Directive, extract_directives
from memory.schema import (
    Episode,
    MemoryContext,
    MemoryResolution,
    MemoryTrace,
    Message,
    SessionContext,
    estimate_tokens,
    new_id,
    now_iso,
)
from memory.session import build_session_context, resolve_query


@dataclass
class _Turn:
    turn_id: int
    query: str
    answer: str = ""
    resolved_query: str = ""
    fields: dict = field(default_factory=dict)
    direct: bool = False


@dataclass
class _State:
    turns: list[_Turn] = field(default_factory=list)
    prefs: dict[str, dict] = field(default_factory=dict)
    override: str = ""
    override_turn: int = 0
    next_turn: int = 1


class WindowMemoryService:
    """可用但仅窗口内有效的基线；跨会话重置，无 Embedding/主题/Episode 层级。"""

    def __init__(self, user_id: str, *, window_turns: int = 6, max_context_tokens: int = 1200):
        self.user_id = user_id
        self.window_turns = window_turns
        self.max_context_tokens = max_context_tokens
        self._sessions: dict[str, _State] = {}
        self._last_trace: dict | None = None

    def _state(self, session_id: str) -> _State:
        return self._sessions.setdefault(session_id, _State())

    def _trim(self, state: _State) -> None:
        if len(state.turns) > self.window_turns:
            state.turns = state.turns[-self.window_turns :]
        oldest = state.turns[0].turn_id if state.turns else 10**9
        state.prefs = {k: v for k, v in state.prefs.items() if v.get("turn", 0) >= oldest}
        if state.override_turn < oldest:
            state.override = ""

    def _prefs(self, state: _State) -> tuple[dict, dict]:
        raw: dict = {"focus": [], "output": []}
        public: dict = {}
        for key, item in state.prefs.items():
            if key == "report_scope":
                raw["report_scope"] = {"memory_id": item["id"], "value": item["value"]}
                public["report_scope"] = item["value"]
                public["report_scope_code"] = (
                    "consolidated" if item["value"] == "合并" else "parent"
                )
            elif key.startswith("focus:"):
                raw["focus"].append({"memory_id": item["id"], "value": item["value"]})
            elif key.startswith("output:"):
                raw["output"].append(
                    {"memory_id": item["id"], "key": key.split(":", 1)[1], "value": item["value"]}
                )
        if raw["focus"]:
            public["focus"] = [x["value"] for x in raw["focus"]]
        if raw["output"]:
            public["output"] = {x["key"]: x["value"] for x in raw["output"]}
        return raw, public

    def _context(self, state: _State) -> SessionContext:
        msgs: list[Message] = []
        eps: list[Episode] = []
        for t in state.turns:
            if not t.direct and (t.fields or t.resolved_query):
                f = t.fields
                eps.append(
                    Episode(
                        episode_id=f"win_{t.turn_id}",
                        user_id=self.user_id,
                        session_id="window",
                        companies=tuple(f.get("companies", ())),
                        periods=tuple(f.get("periods", ())),
                        metrics=tuple(f.get("metrics", ())),
                        dimensions=tuple(f.get("dimensions", ())),
                        scope=tuple(f.get("scope", ())),
                        document_ids=tuple(f.get("document_ids", ())),
                        intent=f.get("intent", "chat"),
                        research_status="window",
                        summary="",
                        source_message_ids=(),
                        created_at=now_iso(),
                        updated_at=now_iso(),
                    )
                )
            msgs.append(
                Message(
                    f"w_u_{t.turn_id}",
                    self.user_id,
                    "window",
                    t.turn_id,
                    "user",
                    t.query,
                    now_iso(),
                )
            )
            if t.answer:
                msgs.append(
                    Message(
                        f"w_a_{t.turn_id}",
                        self.user_id,
                        "window",
                        t.turn_id,
                        "assistant",
                        t.answer,
                        now_iso(),
                    )
                )
        eps.reverse()
        return build_session_context(
            msgs,
            latest_episode=eps[0] if eps else None,
            recent_episodes=eps,
            window_turns=self.window_turns,
        )

    def _remember(self, state: _State, directive: Directive, turn: int) -> None:
        for p in directive.memories:
            if p.category == "preference" and p.key == "report_scope":
                old = state.prefs.get("report_scope")
                state.prefs["report_scope"] = {
                    "id": old["id"] if old else new_id("win"),
                    "value": p.value,
                    "turn": turn,
                }
            elif p.category == "research_interest" and p.key == "focus":
                state.prefs["focus:" + p.value] = {
                    "id": new_id("win"),
                    "value": p.value,
                    "turn": turn,
                }
            elif p.category == "output_preference":
                state.prefs["output:" + p.key] = {
                    "id": new_id("win"),
                    "value": p.value,
                    "turn": turn,
                }
        for item in [v for v in state.prefs.values() if v.get("turn", 0) > turn]:
            item["turn"] = turn

    def _forget(self, state: _State, text: str) -> int:
        remove: list[str] = []
        specific = False
        for key, item in state.prefs.items():
            value = item["value"]
            match = (
                (
                    key == "report_scope"
                    and (re.search("口径|报表", text) or ("合并" in text or "母公司" in text))
                )
                or (key.startswith("focus:") and value in text)
                or (key.startswith("output:") and value in text)
            )
            if match:
                remove.append(key)
                specific = True
        if not specific and re.search(r"偏好|设置|习惯|兴趣", text):
            remove = list(state.prefs)
        for key in remove:
            state.prefs.pop(key, None)
        return len(remove)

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
        session_id = session_id or "default"
        state = self._state(session_id)
        if turn_id is None:
            turn_id = state.next_turn
            state.next_turn += 1
        trace = MemoryTrace(query=query, turn_id=turn_id)
        try:
            if allow_direct:
                directive = extract_directives(query)
                if directive.action != "none":
                    answer = directive.response
                    ops: list[dict] = []
                    if directive.action == "remember":
                        self._remember(state, directive, turn_id)
                        answer = "已记住：" + "；".join(p.value for p in directive.memories) + "。"
                        ops = [
                            {"op": "WINDOW_PREFERENCE", "value": p.value}
                            for p in directive.memories
                        ]
                    elif directive.action == "override":
                        state.override = directive.overrides.get("report_scope", "")
                        state.override_turn = turn_id
                        answer = directive.response
                        ops = [{"op": "WINDOW_OVERRIDE", **directive.overrides}]
                    elif directive.action == "forget":
                        if directive.forget_all:
                            state.turns.clear()
                            state.prefs.clear()
                            state.override = ""
                            answer = "已清空当前窗口内的全部对话与偏好。"
                            ops = [{"op": "WINDOW_FORGET_ALL"}]
                        else:
                            count = self._forget(state, directive.forget_text or query)
                            answer = (
                                f"已删除 {count} 条当前窗口内的相关偏好。"
                                if count
                                else "当前窗口内没有找到匹配的偏好，未删除任何内容。"
                            )
                            ops = [{"op": "WINDOW_FORGET", "count": count}]
                    elif directive.action == "reject":
                        answer = directive.response
                    state.turns.append(_Turn(turn_id, query, answer=answer, direct=True))
                    self._trim(state)
                    trace.resolved_query = query
                    trace.used = bool(ops)
                    trace.levels = ["window"]
                    trace.stop_reason = "window_directive"
                    trace.writes = ops
                    trace.context_tokens = estimate_tokens(answer)
                    trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
                    trace.trace_id = new_id("tr")
                    self._last_trace = trace.to_dict()
                    return MemoryResolution(
                        query,
                        query,
                        memory_trace=trace,
                        handled_direct=True,
                        direct_answer=answer,
                        turn_id=turn_id,
                    )
                direct = self._direct_answer(query, state)
                if direct:
                    state.turns.append(_Turn(turn_id, query, answer=direct, direct=True))
                    self._trim(state)
                    trace.used = True
                    trace.levels = ["window"]
                    trace.stop_reason = "window_memory_query"
                    trace.context_tokens = estimate_tokens(direct)
                    trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
                    return MemoryResolution(
                        query,
                        query,
                        memory_trace=trace,
                        handled_direct=True,
                        direct_answer=direct,
                        turn_id=turn_id,
                    )
            ctx = self._context(state)
            prefmap, public_prefs = self._prefs(state)
            override = {"report_scope": state.override} if state.override else {}
            resolution = resolve_query(query, ctx, preferences=prefmap, session_override=override)
            mem_ids = [x["memory_id"] for x in prefmap.get("focus", [])]
            mem_ids += [x["memory_id"] for x in prefmap.get("output", [])]
            if prefmap.get("report_scope"):
                mem_ids.append(prefmap["report_scope"]["memory_id"])
            public_ctx = MemoryContext(
                session_context=ctx.to_dict(),
                preferences=public_prefs,
                research_context={
                    "history_used": False,
                    "previous": {
                        "companies": ctx.current_companies,
                        "periods": ctx.current_periods,
                        "metrics": ctx.current_metrics,
                        "dimensions": ctx.current_dimensions,
                    },
                },
                memory_ids=mem_ids,
            )
            raw = json.dumps(public_ctx.to_dict(), ensure_ascii=False)
            trace.resolved_query = resolution.resolved_query
            trace.is_followup = resolution.is_followup
            trace.inherited_fields = list(resolution.inherited_fields)
            trace.overridden_fields = list(resolution.overridden_fields)
            trace.memory_ids = list(dict.fromkeys(mem_ids))
            trace.levels = ["window"]
            trace.candidate_counts = {"window_turns": len(state.turns)}
            trace.used = bool(
                resolution.inherited_fields
                or resolution.preferences_applied
                or resolution.overridden_fields
            )
            trace.stop_reason = (
                "clarification"
                if resolution.needs_clarification
                else "window_context_sufficient"
                if trace.used
                else "independent_window_only"
            )
            trace.context_tokens = estimate_tokens(raw)
            trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
            trace.trace_id = new_id("tr")
            self._last_trace = trace.to_dict()
            return MemoryResolution(
                query,
                resolution.resolved_query,
                resolution.is_followup,
                resolution.inherited_fields,
                resolution.overridden_fields,
                resolution.needs_clarification,
                resolution.clarification,
                public_ctx,
                trace,
                False,
                "",
                resolution.fields,
                resolution.preferences_applied,
                turn_id,
            )
        except Exception as exc:
            trace.degraded = True
            trace.degraded_reason = type(exc).__name__
            trace.stop_reason = "window_unavailable"
            trace.elapsed_ms = round((perf_counter() - start) * 1000, 2)
            return MemoryResolution(query, query, memory_trace=trace, turn_id=turn_id)

    def _direct_answer(self, query: str, state: _State) -> str:
        if re.search(r"之前.{0,8}(?:研究|做|看)过什么|研究历史|我之前研究", query):
            resolved = [t.resolved_query for t in state.turns if t.resolved_query]
            return (
                ("最近窗口内研究过：" + "；".join(resolved[-6:]) + "。")
                if resolved
                else "最近窗口内没有研究记录。"
            )
        if re.search(r"我的.{0,4}偏好|你记得我什么|记忆列表", query):
            if not state.prefs:
                return "最近窗口内没有保存的偏好。"
            return (
                "最近窗口内的偏好："
                + "；".join(f"{k.split(':')[0]}={v['value']}" for k, v in state.prefs.items())
                + "。"
            )
        return ""

    def record_turn(
        self,
        query: str,
        resolved_query: str,
        result,
        *,
        session_id: str | None = None,
        turn_id: int | None = None,
        resolution: MemoryResolution | None = None,
    ) -> dict:
        from memory.resolver import MemoryService

        session_id = session_id or "default"
        state = self._state(session_id)
        if turn_id is None:
            turn_id = state.next_turn
            state.next_turn += 1
        fields = MemoryService._episode_fields(None, result, resolved_query)
        state.turns.append(
            _Turn(
                turn_id,
                query,
                answer=getattr(result, "answer", ""),
                resolved_query=resolved_query,
                fields=fields,
            )
        )
        self._trim(state)
        if resolution and resolution.memory_trace:
            resolution.memory_trace.turn_id = turn_id
            self._last_trace = resolution.memory_trace.to_dict()
        return {"episode_id": f"win_{turn_id}", "writes": []}

    def recall(self, query: str, session_id: str | None = None) -> str:
        state = self._state(session_id or "default")
        ctx = self._context(state)
        lines = ["以下是最近窗口内的对话背景，不能作为财报证据。"]
        lines += [f"{m['role']}: {m['content'][:120]}" for m in ctx.recent_messages[-6:]]
        return "\n".join(lines)[:600]

    def remember(self, query: str, answer: str) -> None:
        state = self._state("default")
        state.turns.append(_Turn(state.next_turn, query, answer=answer, direct=True))
        state.next_turn += 1
        self._trim(state)

    def get_memory_trace(self, trace_id: str | None = None) -> dict | None:
        return self._last_trace

    def memory_snapshot(self) -> dict[str, list[str]]:
        values: list[str] = []
        for state in self._sessions.values():
            values.extend(item["value"] for item in state.prefs.values())
        return {"active_values": list(dict.fromkeys(values))}

    def clear_session(self, session_id: str) -> dict:
        self._sessions.pop(session_id, None)
        return {"turns": 1}

    def close(self) -> None:
        self._sessions.clear()
