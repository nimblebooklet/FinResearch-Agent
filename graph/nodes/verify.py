"""结构、来源和计算校验。此处不调用模型，也不判定自然语言的语义蕴含。"""

from agent.executor.aggregate import validate
from graph.deps import Dependencies
from graph.state import AgentState
from rag.calculator import calculate, scoped_growth
from rag.generator import Status
from rag.generator.citation import bind_citations, evidence_index
from rag.router import Task


def _rag_valid(state: AgentState, deps: Dependencies) -> bool:
    result = state["rag"]
    context = state["context"]
    if (result.query != state["query"] or context.query != result.query
            or result.task != state["decision"].intent or not result.answer.strip()):
        return False
    answer = result.generated
    entries = answer.claims + answer.operands
    if answer.status == Status.INSUFFICIENT:
        return not (entries or result.citations or result.calculation or result.scoped_calculations)
    if answer.status == Status.ANSWERED and not entries:
        return False
    if any(not entry.evidence_ids for entry in entries):
        return False
    if bind_citations(answer, evidence_index(context)).citations != result.citations:
        return False

    indexed = deps.pipeline().searcher.retriever.by_id
    for ref in result.citations:
        if not ref.spans or (state["doc_id"] is not None and ref.doc_id != state["doc_id"]):
            return False
        for span in ref.spans:
            item = indexed.get(span.chunk_id)
            if item is None:
                return False
            chunk = item.chunk
            if (span.doc_id != ref.doc_id or chunk.doc_id != span.doc_id
                    or span.page != chunk.page
                    or not chunk.start <= span.start < span.end <= chunk.end
                    or span.text != chunk.text[span.start - chunk.start:span.end - chunk.start]):
                return False
    if result.task != Task.CALCULATION:
        return not (result.calculation or result.scoped_calculations or answer.operands)
    if result.status == Status.ANSWERED:
        return (not result.scoped_calculations
                and result.calculation == calculate(result.query, answer))
    if result.calculation:
        return False
    if result.scoped_calculations:
        return result.scoped_calculations == scoped_growth(result.query, answer)
    return True


def verify(state: AgentState, deps: Dependencies) -> dict:
    if state.get("error"):
        return {"verified": False}
    if "research" in state:
        if validate(state["research"], state["planning"].plan):
            return {"verified": True}
        return {"verified": False, "error": "全局引用校验失败。"}
    if "planning" in state and (state["plan_only"] or state["planning"].status in (
        "clarify", "missing_documents"
    )):
        planning = state["planning"]
        if planning.status in ("clarify", "missing_documents") or (
            planning.plan and planning.plan.original_query == state["query"]
        ):
            return {"verified": True}
        return {"verified": False, "error": "研究计划校验失败。"}
    try:
        if state.get("catalog"):
            valid = bool(state.get("text"))
        elif state["decision"].branch == "rag":
            valid = _rag_valid(state, deps)
        else:
            valid = bool(state.get("text", "").strip())
    except (ValueError, KeyError):
        valid = False
    if not valid:
        return {"verified": False, "error": "结果校验失败，已拦截本次回答。"}
    return {"verified": True}
