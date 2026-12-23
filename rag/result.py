"""单轮问答结果。保留原始生成结果，派生计算单独展示。"""

from dataclasses import asdict, dataclass, field

from rag.calculator import Calculation
from rag.compressor import CompressedEvidence
from rag.generator import GeneratedAnswer, Status
from rag.router import Task


@dataclass
class RAGTrace:
    doc_id: str | None = None
    task: str = ""
    span_chunk_ids: list[str] = field(default_factory=list)
    candidate_ids: list[str] = field(default_factory=list)
    ranked_ids: list[str] = field(default_factory=list)
    evidence_ids: dict[str, str] = field(default_factory=dict)
    original_tokens: int = 0
    compressed_tokens: int = 0
    budget_exhausted: bool = False
    rerank_fallback: bool = False
    chat_calls: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)
    generation_attempts: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class RAGResult:
    query: str
    task: Task
    generated: GeneratedAnswer
    trace: RAGTrace
    calculation: Calculation | None = None
    calculation_error: str = ""
    scoped_calculations: tuple[Calculation, ...] = ()

    @property
    def status(self) -> Status:
        return Status.PARTIAL if self.calculation_error else self.generated.status

    @property
    def limitations(self) -> tuple[str, ...]:
        return self.generated.limitations + (
            (self.calculation_error,) if self.calculation_error else ()
        )

    @property
    def citations(self) -> tuple[CompressedEvidence, ...]:
        return self.generated.citations

    @property
    def answer(self) -> str:
        text = self.generated.answer
        if self.calculation_error:
            return f"{text}\n未计算。{self.calculation_error}"
        if self.scoped_calculations:
            lines = ["按各自报表分别计算，未选定单一口径。"]
            for item in self.scoped_calculations:
                refs = "".join(f"[{eid}]" for eid in item.evidence_ids)
                lines.append(f"{item.scope} · {item.operation} {item.value}{item.unit} "
                             f"（{item.formula}）{refs}")
            return "\n".join([*lines, text])
        c = self.calculation
        if c:
            refs = "".join(f"[{eid}]" for eid in c.evidence_ids)
            return f"{c.operation}为 {c.value}{c.unit} {refs}\n算式 {c.formula}\n{text}"
        return text

    def to_dict(self) -> dict:
        return {
            "query": self.query, "task": self.task, "status": self.status,
            "answer": self.answer, "limitations": self.limitations,
            "claims": [asdict(c) for c in self.generated.claims],
            "operands": [asdict(o) for o in self.generated.operands],
            "citations": [asdict(c) for c in self.citations],
            "calculation": asdict(self.calculation) if self.calculation else None,
            "scoped_calculations": [asdict(c) for c in self.scoped_calculations],
            "trace": asdict(self.trace),
        }
