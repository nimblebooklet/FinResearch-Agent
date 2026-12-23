from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal["chat", "fact", "analysis", "calculation", "clarify"]
Route = Literal["chat", "fast", "deep_research", "clarify"]


@dataclass(frozen=True)
class RouterInput:
    query: str
    task: str = "auto"
    doc_id: str | None = None
    mode: str = "auto"
    session_context: dict | None = None
    memory_context: dict | None = None


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    intent: Intent
    route: Route | None = None
    companies: list[str] = Field(default_factory=list, max_length=10)
    periods: list[str] = Field(default_factory=list, max_length=10)
    dimensions: list[str] = Field(default_factory=list, max_length=12)


@dataclass(frozen=True)
class RouteDecision:
    intent: Intent
    source: Literal["rule", "model", "manual", "fallback"]
    route: Route
    reason_code: str
    local_reply: str = ""
    companies: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()
    dimensions: tuple[str, ...] = ()
    calls: int = 0
    tokens: int | None = 0

    @property
    def branch(self):
        return "chat" if self.route in ("chat", "clarify") else "rag"

    @property
    def complexity(self):
        if self.route == "deep_research":
            return "high"
        return "medium" if self.intent in ("calculation", "analysis") else "low"

    @property
    def output_type(self):
        if self.route == "deep_research":
            return "report"
        return "conversation" if self.branch == "chat" else "answer"
