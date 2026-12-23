"""编译一次，逐次创建互相独立的 LangGraph 状态。"""

from collections.abc import Callable
from dataclasses import replace
from time import monotonic, perf_counter

from langgraph.graph import END, START, StateGraph

from agent.evidence.decision import request
from agent.progress import emit
from agent.router.schema import RouteDecision
from config.settings import Settings
from graph.deps import Dependencies
from graph.nodes.dispatch import chat, rag, supervisor
from graph.nodes.executor import executor
from graph.nodes.planner import next_stage, render, research_plan
from graph.nodes.react import after_step, plan, tools
from graph.nodes.report import verify_report, write_report
from graph.nodes.verify import verify
from graph.state import AgentInput, AgentResult, AgentState, Step
from rag.router import Task


def _timed(name: str, fn: Callable, deps: Dependencies) -> Callable:
    def run(state: AgentState) -> dict:
        emit("node_started", node=name)
        start = perf_counter()
        update = fn(state, deps)
        elapsed = round((perf_counter() - start) * 1000, 2)
        calls = 0
        outcome = "ok"
        if name == "supervisor":
            decision = update["decision"]
            calls = decision.calls
            if decision.source == "fallback":
                outcome = "fallback"
        elif name == "research_plan":
            calls = update["planning"].calls
            if update["planning"].status == "failed":
                outcome = "fallback"
        elif name == "executor" and "research" in update:
            summary = update["research"].summary
            calls = summary["usage"]["calls"] - summary["prior_calls"]
            outcome = update["research"].status
        elif name == "write_report":
            work = update.get("report_work")
            calls = work[2]["calls"] if work else 0
            outcome = "ok" if work else "skipped"
        elif name == "verify_report":
            outcome = update["report"]["mode"] if update.get("report") else "skipped"
        elif name == "chat":
            calls = int(not state["decision"].local_reply)
        elif name == "plan":
            calls = int(update.get("stop") != "unsupported")
            if update.get("stop") not in (None, "finish"):
                outcome = "fallback"
        elif name in ("rag", "tools") and "rag_trace" in update:
            calls = update["rag_trace"].chat_calls
            if update["rag_trace"].rerank_fallback:
                outcome = "fallback"
        if update.get("error"):
            outcome = "error"
        elif update.get("verified") is False:
            outcome = "skipped"
        tool = state["pending"]["name"] if name == "tools" else ""
        emit("node_completed", node=name, elapsed=elapsed, outcome=outcome, tool=tool)
        if name == "supervisor":
            emit("route_decided", route=decision.route)
        if name == "research_plan" and update["planning"].plan:
            emit("plan_created", tasks=[t.title for t in update["planning"].plan.tasks])
        step = Step(name, elapsed, calls, outcome, tool)
        return {**update, "steps": [*state.get("steps", ()), step]}

    return run


def _branch(state: AgentState) -> str:
    if state["plan_only"] or state["decision"].route == "deep_research":
        return "research_plan"
    if state.get("catalog"):
        return "plan"
    if state["react"] and state["decision"].branch == "rag":
        return "plan"
    return state["decision"].branch


def build_graph(deps: Dependencies):
    graph = StateGraph(AgentState, input_schema=AgentInput)
    for node in (supervisor, chat, rag, verify, research_plan, executor, plan, tools,
                 write_report, verify_report):
        graph.add_node(node.__name__, _timed(node.__name__, node, deps))
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", _branch, ["chat", "rag", "plan", "research_plan"])
    graph.add_conditional_edges("research_plan", next_stage, ["plan", "verify", "executor"])
    graph.add_edge("executor", "verify")
    graph.add_conditional_edges("plan", after_step, ["tools", "rag"])
    graph.add_conditional_edges("tools", after_step, ["plan", "rag", "verify"])
    graph.add_edge("chat", "verify")
    graph.add_edge("rag", "verify")
    graph.add_conditional_edges("verify", lambda s: "write_report" if (
        s.get("reports") and s["verified"] and s.get("research")
        and s["research"].status != "error"
    ) else END, ["write_report", END])
    graph.add_edge("write_report", "verify_report")
    graph.add_edge("verify_report", END)
    return graph.compile()


class SingleAgent:
    def __init__(self, deps: Dependencies):
        self.deps = deps
        self.max_workers = deps.limits.workers
        self.graph = build_graph(deps)

    @classmethod
    def from_settings(cls, settings: Settings) -> "SingleAgent":
        return cls(Dependencies.from_settings(settings))

    def ask(
        self, query: str, *, task: str = "auto", doc_id: str | None = None,
        react: bool = False,
        mode: str = "auto",
        plan_only: bool = False,
        workers: int | None = None,
        reports: bool = True,
        session_id: str | None = None,
    ) -> AgentResult:
        query = query.strip()
        if workers is not None and (
            type(workers) is not int or not 1 <= workers <= self.max_workers
        ):
            raise ValueError(f"并发数必须在 1 到 {self.max_workers} 之间")
        if plan_only:
            if react or mode not in ("auto", "deep"):
                raise ValueError("仅规划与快速模式或 --react 冲突")
            mode = "deep"
        if mode not in ("auto", "fast", "deep") or (react and mode != "auto"):
            raise ValueError("执行模式无效或与 --react 冲突")
        if not query:
            raise ValueError("问题不能为空")
        if task != "auto":
            task = Task(task).value
        if doc_id is not None and not doc_id.strip():
            raise ValueError("文档编号不能为空")
        original_query = query
        resolution = None
        if (session_id is not None and self.deps.memory is not None
                and hasattr(self.deps.memory, "resolve")):
            try:
                resolution = self.deps.memory.resolve(query, session_id=session_id)
                query = resolution.resolved_query or query
            except Exception:
                resolution = None
        if resolution and resolution.memory_trace:
            emit("memory_recalled", levels=resolution.memory_trace.levels)
        if resolution is not None and (resolution.handled_direct or resolution.needs_clarification):
            if resolution.handled_direct:
                decision = RouteDecision("chat", "rule", "chat", "memory_command",
                                         local_reply=resolution.direct_answer)
                status, answer = "answered", resolution.direct_answer
                outcome = "memory_command"
            else:
                decision = RouteDecision("clarify", "rule", "clarify", "memory_missing_context",
                                         local_reply=resolution.clarification)
                status, answer = "clarify", resolution.clarification
                outcome = "clarify"
            result = AgentResult(
                original_query, decision, status, answer,
                (Step("memory", 0.0, 0, outcome),), True, None, None,
                original_query=original_query, resolved_query=query,
            )
            if not resolution.handled_direct:
                try:
                    self.deps.memory.record_turn(
                        original_query, query, result, session_id=session_id,
                        turn_id=resolution.turn_id, resolution=resolution,
                    )
                except Exception:
                    pass
            memory = self._memory_payload(resolution)
            return AgentResult(
                original_query, decision, status, answer,
                (Step("memory", 0.0, 0, outcome),), True, None, None,
                original_query=original_query, resolved_query=query, memory=memory,
            )
        state = self.graph.invoke({"query": query, "task": task, "doc_id": doc_id,
                                   "workers": workers or self.max_workers, "started": monotonic(),
                                   "react": react, "mode": mode, "plan_only": plan_only,
                                   "reports": reports, "session_id": session_id,
                                   "original_query": original_query, "resolved_query": query,
                                   "memory_resolution": (
                                       resolution.to_dict() if resolution else None
                                   ),
                                   "memory_context": (resolution.memory_context.to_dict()
                                                      if resolution and resolution.memory_context
                                                      else None),
                                   "session_context": (resolution.resolved_session_context
                                                       if resolution else None)})
        decision = state["decision"]
        planning = state.get("planning")
        result = state.get("rag") if state["verified"] else None
        research = state.get("research") if state["verified"] else None
        if not state["verified"]:
            status, answer = "error", state["error"]
        elif research:
            status, answer = research.status, research.answer
            if state.get("report"):
                answer = state["report"]["markdown"]
                if status == "completed" and any(
                    c["status"] not in ("verified", "recovered")
                    for c in state["report"]["coverage"]
                ):
                    status = "partial"
        elif planning and next_stage(state) == "verify":
            status = planning.status
            answer = render(planning.plan) if planning.plan else planning.message
        elif result:
            status, answer = result.status.value, result.answer
        else:
            status = "clarify" if decision.intent == "clarify" else "answered"
            answer = state["text"]
        if planning and next_stage(state) == "plan":
            preview = render(planning.plan) if planning.plan else planning.message
            answer = preview + "\n\n以下为单次 ReAct 问答，尚未生成完整研究报告。\n" + answer
        if not plan_only and not state.get("report") and (result or planning):
            prompt = request(status)
            if prompt and prompt not in answer and "请上传" not in answer:
                answer += "\n"+prompt
        final = AgentResult(
            original_query, decision, status, answer, tuple(state["steps"]),
            state["verified"] and status != "error", result, state.get("rag_trace"),
            state.get("stop", ""), planning,
            research, state.get("report"),
            original_query=original_query, resolved_query=query,
        )
        memory = None
        if resolution is not None and self.deps.memory is not None:
            try:
                self.deps.memory.record_turn(
                    original_query, query, final, session_id=session_id,
                    turn_id=resolution.turn_id, resolution=resolution,
                )
            except Exception:
                pass
            memory = self._memory_payload(resolution)
        return replace(final, memory=memory) if memory is not None else final

    @staticmethod
    def _memory_payload(resolution) -> dict:
        return {
            "original_query": resolution.original_query,
            "resolved_query": resolution.resolved_query,
            "turn_id": resolution.turn_id,
            "used": bool(resolution.memory_trace and resolution.memory_trace.used),
            "handled_direct": resolution.handled_direct,
            "needs_clarification": resolution.needs_clarification,
            "inherited_fields": resolution.inherited_fields,
            "overridden_fields": resolution.overridden_fields,
            "preferences_applied": resolution.preferences_applied,
            "resolution": resolution.to_dict(),
            "trace": resolution.memory_trace.to_dict() if resolution.memory_trace else None,
        }
