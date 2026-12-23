"""为明确的年度财务查询复用正式报表定位和原文核验。"""
import re
from dataclasses import dataclass, replace
from types import SimpleNamespace

from agent.evidence.inventory import warning
from agent.evidence.matcher import amounts
from agent.evidence.strategy import TABLES, statement_index
from agent.planner.domain import DATA, aliases, documents
from agent.planner.priorities import INVENTORY, TERMS
from rag.calculator import CannotCalculate, calculate
from rag.compressor import CompressedContext
from rag.generator import Claim, GeneratedAnswer, Status
from rag.result import RAGResult, RAGTrace
from rag.router import Operation, Task, operation


@dataclass(frozen=True)
class Need:
    company: str
    metric: str
    years: tuple[str, ...]
    scope: str
    task: Task


def parse(query, task):
    q = re.sub(r"\s+", "", query)
    companies = [k for k in DATA["aliases"] if any(a in q for a in aliases(k))]
    for term, name in TERMS.items():
        if name in (*INVENTORY, "归母净利润"):
            q = q.replace(term, name)
    scopes = [s for s in ("合并", "母公司") if s in q]
    pool = set().union(*TABLES.values(), INVENTORY)
    metrics = {m for m in pool if m in q and not any(m in n and n in q and m != n for n in pool)}
    years = sorted(set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", q)), reverse=True)
    if (len(companies) != 1 or len(scopes) > 1 or len(metrics) != 1 or not years
            or task not in (Task.FACT, Task.CALCULATION)):
        return
    company, metric = companies[0], metrics.pop()
    if task == Task.CALCULATION:
        if operation(q) != Operation.GROWTH or len(years) > 2:
            return
        if len(years) == 1:
            if "同比" not in q:
                return
            years.append(str(int(years[0])-1))
        if int(years[0])-int(years[1]) != 1 or (
            "较" in q and years[1] in q and q.index(years[1]) < q.index(years[0])
        ):
            return
        q = re.sub("同比增长率|增长率|同比|增幅|增速|相较于|较|相比", "", q)
    elif len(years) != 1:
        return
    for token in [*aliases(company), metric, *scopes, *years]:
        q = q.replace(token, "")
    if metric in INVENTORY and task == Task.FACT:
        q = q.replace("万元", "元")
    if re.sub(r"请问|请查询|查询|查一下|年度|口径|利润表中?|现金流量表中?|资产负债表中?|"
              r"是多少|多少|金额|人民币|年末|年的|[年的是为元？?。！!，,]", "", q):
        return
    return Need(company, metric, tuple(years), scopes[0] if scopes else "", Task(task))


def locate(need, retriever, doc_id):
    titles = getattr(retriever, "doc_titles", None)
    if not isinstance(titles, dict):
        return
    docs = [d for d in documents(need.company, titles) if doc_id is None or doc_id == d]
    if len(docs) != 1:
        return
    doc = docs[0]
    index = statement_index(i for i in retriever.by_id.values() if i.doc_id == doc)
    candidates = index.get((doc, need.metric), ())
    if not candidates and not need.scope and need.metric not in INVENTORY:
        return
    refs = []
    for e in candidates:
        if need.scope and not e.spans[0].text.startswith(need.scope):
            continue
        eid = f"E{len(refs)+1}"
        refs.append(replace(e, evidence_id=eid, text=e.text.replace("[E1]", f"[{eid}]", 1)))
    return doc, tuple(refs)


def evidence_context(query, task, doc, refs):
    text = "\n\n".join(e.text for e in refs)
    tokens = len(text)
    ctx = CompressedContext(query, refs, text, tokens, tokens, float(bool(text)), "chars", False)
    ids = [e.chunk_id for e in refs]
    trace = RAGTrace(doc_id=doc, task=task, candidate_ids=ids, ranked_ids=ids,
                     span_chunk_ids=list(dict.fromkeys(s.chunk_id for e in refs for s in e.spans)),
                     evidence_ids={e.evidence_id: e.chunk_id for e in refs},
                     original_tokens=tokens, compressed_tokens=tokens)
    return ctx, trace


def exact(query, task, doc_id, retriever, pipeline=None):
    need = parse(query, task)
    if not need:
        return
    located = locate(need, retriever, doc_id)
    if not located:
        return
    doc, refs = located
    ops, missing = [], []
    extra = None
    for year in need.years:
        req = SimpleNamespace(company=need.company, metric=need.metric, period=year,
                              scope=need.scope)
        def matches(entries, requirement=req):
            return [op for e in entries for op in amounts(requirement, e)
                    if (op.scope or need.metric in INVENTORY)
                    and (not need.scope or op.scope == need.scope)]

        candidates = matches(refs)
        if (not candidates and pipeline is not None and extra is None
                and need.metric not in INVENTORY):
            table = next(t for t, ms in TABLES.items() if need.metric in ms)
            hint = f"{need.scope}{table} {year}年度 单位 {need.metric}"
            context, extra = pipeline.retrieve(query, doc_id=doc, task=task, hint=hint)
            for e in context.evidences:
                if e.doc_id != doc or not any(
                    s.text.strip() in ("合并"+table, "母公司"+table) for s in e.spans
                ):
                    continue
                eid = f"E{len(refs)+1}"
                refs += (replace(e, evidence_id=eid,
                                 text=e.text.replace(f"[{e.evidence_id}]", f"[{eid}]", 1)),)
            candidates = matches(refs)
        if not candidates:
            missing.append(year)
            continue
        if len({(o.scope, o.value, o.unit) for o in candidates}) != 1:
            ambiguous = len({o.scope for o in candidates}) > 1
            status = Status.AMBIGUOUS if ambiguous else Status.CONFLICT
            ctx, trace = evidence_context(query, need.task, doc, refs)
            claims = tuple(Claim(f"{o.company}{year}年{o.scope}口径{o.metric}为"
                                 f"{o.value}{o.unit}。", o.evidence_ids) for o in candidates)
            source = tuple(e for e in refs if any(e.evidence_id in o.evidence_ids
                                                 for o in candidates))
            answer = GeneratedAnswer(status, claims, citations=source)
            return RAGResult(query, need.task, answer, trace), ctx
        ops.append(candidates[0])
    if missing:
        if not pipeline:
            return
        bound = tuple(dict.fromkeys(k for o in ops for k in o.evidence_ids))
        citations = tuple(e for e in refs if e.evidence_id in bound)
        ctx, trace = evidence_context(query, need.task, doc, citations)
        if extra:
            trace.latency_ms.update(extra.latency_ms)
            trace.candidate_ids = extra.candidate_ids
            trace.ranked_ids = extra.ranked_ids
            trace.rerank_fallback = extra.rerank_fallback
        claims = tuple(Claim(f"{o.company}{o.period}年{o.scope}口径{o.metric}为"
                             f"{o.value}{o.unit}。", o.evidence_ids) for o in ops)
        gap = "、".join(missing)+"年"+need.scope+need.metric
        answer = GeneratedAnswer(Status.PARTIAL if ops else Status.INSUFFICIENT, claims,
                                 limitations=(f"未找到可核实的{gap}，信息不足。",),
                                 citations=citations)
        return RAGResult(query, need.task, answer, trace), ctx
    unit = re.search("万元|元", query)
    if len({o.scope for o in ops}) != 1 or (unit and ops[0].unit != unit[0]):
        ctx, trace = evidence_context(query, need.task, doc, refs)
        answer = GeneratedAnswer(Status.INSUFFICIENT,
                                 limitations=("期间之间口径不一致或金额单位与请求不符。",))
        return RAGResult(query, need.task, answer, trace), ctx
    bound = tuple(dict.fromkeys(k for o in ops for k in o.evidence_ids))
    citations = tuple(next(e for e in refs if e.evidence_id == k) for k in bound)
    ctx, trace = evidence_context(query, need.task, doc, citations)
    calc = None
    if need.task == Task.FACT:
        op = ops[0]
        basis = op.scope+"口径" if op.scope else "存货分类表披露的"
        text = f"{op.company}{op.period}年{basis}{op.metric}为{op.value}{op.unit}。"
        notes = tuple(w for e in citations if e.source == "inventory" and (w := warning(e)))
        answer = GeneratedAnswer(Status.ANSWERED, (Claim(text, bound),),
                                 limitations=notes, citations=citations)
    else:
        answer = GeneratedAnswer(Status.ANSWERED, operands=tuple(ops), citations=citations)
        try:
            calc = calculate(query, answer)
        except CannotCalculate as exc:
            answer = GeneratedAnswer(Status.INSUFFICIENT, limitations=(str(exc),))
    return RAGResult(query, need.task, answer, trace, calc), ctx
