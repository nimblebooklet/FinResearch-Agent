from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
TaskID = Annotated[str, StringConstraints(pattern=r"^T[1-6]$")]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DraftTask(Record):
    task_id: TaskID
    title: Label
    objective: Label
    dimension: Label
    metrics: list[Label] = Field(min_length=1, max_length=8)
    depends_on: list[TaskID] = Field(default_factory=list, max_length=5)


class Draft(Record):
    research_goal: Label
    companies: list[Label] = Field(max_length=8)
    tasks: list[DraftTask] = Field(min_length=1, max_length=6)


class EvidenceRequirement(Record):
    requirement_id: str
    company: str
    period: str
    scope: str | None
    metric: str
    evidence_type: Literal["financial_fact", "disclosure", "narrative"]
    required: bool = True
    priority: Literal["required", "supporting", "optional"] = "required"
    comparison: bool = False


class ResearchTask(DraftTask):
    task_type: Literal["research", "cross_analysis"]
    queries: list[Annotated[str, Field(min_length=1, max_length=240)]] = Field(max_length=4)
    evidence_ids: list[str]
    suggested_tools: list[str]
    priority: int


class Chapter(Record):
    title: str
    task_ids: list[str]


class ResearchPlan(Record):
    plan_id: str
    original_query: str
    research_goal: str
    companies: list[str]
    periods: list[str]
    document_ids: dict[str, list[str]]
    tasks: list[ResearchTask]
    evidence_requirements: list[EvidenceRequirement]
    requested_metrics: list[str] = Field(default_factory=list)
    batches: list[list[str]]
    report_outline: list[Chapter]
    assumptions: list[str]
    limitations: list[str]
    executed: bool = False


class PlanningResult(Record):
    status: Literal["planned", "clarify", "missing_documents", "failed"]
    plan: ResearchPlan | None = None
    message: str = ""
    calls: int = 0
    tokens: int = 0
    errors: list[str] = Field(default_factory=list)
    elapsed_ms: float = 0
