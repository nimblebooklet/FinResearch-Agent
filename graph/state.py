"""一次调用的图状态和公开结果。服务客户端、密钥不进入图状态。"""

from dataclasses import asdict, dataclass
from typing import TypedDict

from agent.executor.schema import ResearchResult
from agent.planner.schema import PlanningResult
from agent.router.schema import RouteDecision
from rag.compressor import CompressedContext, CompressedEvidence
from rag.result import RAGResult, RAGTrace


@dataclass(frozen=True)
class Step:
    node: str
    elapsed_ms: float
    chat_calls: int
    outcome: str
    tool: str = ""


class AgentInput(TypedDict):
    query: str
    task: str
    doc_id: str | None
    react: bool
    mode: str
    plan_only: bool
    reports: bool
    workers: int
    started: float
    session_id: str | None


class AgentState(AgentInput, total=False):
    report_work: tuple | None
    report: dict | None
    research: ResearchResult
    planning: PlanningResult
    decision: RouteDecision
    text: str
    rag: RAGResult
    context: CompressedContext
    rag_trace: RAGTrace
    error: str
    steps: list[Step]
    verified: bool
    messages: list[dict]
    pending: dict | None
    used: list[tuple[str, str]]
    catalog: bool
    stop: str
    original_query: str
    resolved_query: str
    memory_resolution: dict | None
    memory_context: dict | None
    session_context: dict | None


@dataclass(frozen=True)
class AgentResult:
    query: str
    decision: RouteDecision
    status: str
    answer: str
    steps: tuple[Step, ...]
    verified: bool
    rag: RAGResult | None
    rag_trace: RAGTrace | None
    stop: str = ""
    planning: PlanningResult | None = None
    research: ResearchResult | None = None
    report: dict | None = None
    original_query: str = ""
    resolved_query: str = ""
    memory: dict | None = None

    @property
    def citations(self) -> tuple[CompressedEvidence, ...]:
        if self.research:
            return self.research.citations
        return self.rag.citations if self.rag else ()

    @property
    def trace(self) -> dict:
        d = self.decision
        backend = "react" if any(s.node == "plan" for s in self.steps) else d.branch
        if self.planning and backend != "react":
            backend = "planner"
        if any(s.node == "executor" for s in self.steps):
            backend = "executor"
        return {
            "report": self.report["usage"] if self.report else None,
            "research": self.research.summary if self.research else None,
            "planner": self.planning.model_dump(exclude={"plan"}) if self.planning else None,
            "route": d.route, "reason_code": d.reason_code, "complexity": d.complexity,
            "output_type": d.output_type, "execution_backend": backend,
            "companies": d.companies, "periods": d.periods, "dimensions": d.dimensions,
            "router_llm_calls": d.calls, "router_tokens": d.tokens,
            "router_latency_ms": self.steps[0].elapsed_ms,
            "path": [s.node for s in self.steps],
            "steps": [asdict(s) for s in self.steps],
            "route_source": self.decision.source,
            "stop": self.stop,
            "chat_calls": sum(s.chat_calls for s in self.steps),
            "verified": self.verified,
            "rag": asdict(self.rag_trace) if self.rag_trace else None,
            "memory": self.memory,
            "memory_extra_llm_calls": ((self.memory or {}).get("trace") or {}).get(
                "extra_llm_calls", 0),
        }

    def to_dict(self) -> dict:
        data = self.rag.to_dict() if self.rag else {"citations": []}
        data.update(query=self.query, task=self.decision.intent, status=self.status,
                    answer=self.answer, trace=self.trace)
        if self.planning and self.planning.plan:
            data["research_plan"] = self.planning.plan.model_dump()
        if self.research:
            data.update(self.research.to_dict(), answer=self.answer, status=self.status)
        if self.report:
            data.update(report=self.report, answer=self.answer)
        data["original_query"] = self.original_query or self.query
        data["resolved_query"] = self.resolved_query or self.query
        if self.memory is not None:
            data["memory"] = self.memory
        if not self.verified:
            data["error"] = self.answer
        return data
