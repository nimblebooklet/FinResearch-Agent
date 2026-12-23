from dataclasses import asdict, dataclass, field
from typing import Literal

from rag.compressor import CompressedEvidence
from rag.result import RAGResult

Status = Literal["completed", "partial", "insufficient", "failed", "blocked", "cancelled"]


@dataclass
class Usage:
    calls: int = 0
    tokens: int = 0
    tools: int = 0
    searches: int = 0
    reused: int = 0
    unknown_usage: int = 0


@dataclass
class TaskResult:
    task_id: str
    status: Status
    mode: str = ""
    parts: list[RAGResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    events: list[str] = field(default_factory=list)
    start_ms: int | None = None
    end_ms: int | None = None
    findings: list = field(default_factory=list)
    recovery: dict = field(default_factory=dict)
    dependencies: dict = field(default_factory=dict)

    @property
    def useful(self):
        return self.status in ("completed", "partial") and any(p.citations for p in self.parts)

    def trace(self):
        elapsed = self.end_ms-self.start_ms if self.start_ms is not None else 0
        return dict(task_id=self.task_id, status=self.status, mode=self.mode,
                    start_ms=self.start_ms, end_ms=self.end_ms, latency_ms=elapsed,
                    events=self.events,
                    usage=asdict(self.usage), limitations=self.notes)


@dataclass
class ResearchResult:
    research_id: str
    status: str
    tasks: list[dict]
    citations: tuple[CompressedEvidence, ...]
    summary: dict
    limitations: list[str]
    answer: str

    def to_dict(self):
        return asdict(self)
