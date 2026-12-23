"""证据可获取与已被回答引用分开记录。"""
import re
from dataclasses import replace
from decimal import Decimal

from agent.evidence.matcher import amounts, lines, narrative, relevant_topic
from agent.evidence.schema import Finding
from rag.calculator import RATIOS, CannotCalculate, research_ratio
from rag.generator import GeneratedAnswer, Status
from rag.result import RAGResult, RAGTrace
from rag.router import Task


def choose(req, refs):
    values = [o for e in refs for o in amounts(req, e) if not req.scope or o.scope == req.scope]
    if not values:
        return None, None
    groups = {}
    for op in values:
        key = (op.period, op.scope)
        val = Decimal(op.value.replace(",", "")), op.unit
        if key in groups and groups[key] != val:
            return None, "conflict"
        groups[key] = val
    if len({o.period for o in values}) != 1:
        return None, "ambiguous"
    scopes = {o.scope for o in values if o.scope}
    if len(scopes) > 1:
        return None, "ambiguous"
    return max(values, key=lambda o: bool(o.scope)), None


def inspect(req, refs, docs, question):
    rid = req.requirement_id
    if not docs.get(req.company):
        return Finding(rid, "unavailable", "缺少对应企业文档")
    refs = [e for e in refs if e.doc_id in docs[req.company]]
    if req.evidence_type == "narrative":
        for ref in refs:
            if narrative(req, ref, question):
                return Finding(rid, "satisfied", evidence_ids=(ref.evidence_id,),
                               period=req.period, scope=req.scope or "")
    else:
        op, issue = choose(req, refs)
        if issue:
            return Finding(rid, issue, "同指标数据冲突或口径、期间无法唯一确定")
        if op:
            return Finding(rid, "satisfied", evidence_ids=op.evidence_ids, value=op.value,
                           unit=op.unit, scope=op.scope, period=op.period)
    if any(req.metric in "".join(lines(e)) for e in refs):
        return Finding(rid, "ambiguous", "需核对指标、年份、单位或报表口径")
    return Finding(rid, "missing", "没有可核实的目标证据")


def disclosure_only(question):
    return bool(re.search(r"(?:原文|直接|明确|只|仅|已|实际).{0,8}(?:披露|列示)|"
                          r"(?:不|无需|禁止|不得).{0,4}(?:推算|计算)|披露(?:的|值|数值)", question))


def derive(req, refs, docs, meter):
    # One complete scope is usable even if a different statement has only one operand.
    pairs = []
    for scope in ([req.scope] if req.scope else ["合并", "母公司"]):
        ops = []
        for metric in RATIOS[req.metric]:
            op, issue = choose(req.model_copy(update={"metric": metric, "scope": scope}),
                               [e for e in refs if e.doc_id in docs[req.company]])
            if issue:
                return
            if op:
                ops.append(op)
        if len(ops) == 2:
            pairs.append(ops)
    if len(pairs) != 1:
        return
    ops = pairs[0]
    ids = {i for op in ops for i in op.evidence_ids}
    answer = GeneratedAnswer(Status.ANSWERED, operands=tuple(ops),
                             citations=tuple(e for e in refs if e.evidence_id in ids))
    meter.reserve("calculate_financial", tools=1)
    try:
        calc = research_ratio(req.metric, answer)
    except CannotCalculate:
        return
    return RAGResult(req.metric, Task.CALCULATION, answer, RAGTrace(task=Task.CALCULATION), calc)


def audit(reqs, parts, docs, question):
    """复核被引用的结果，独立于模型自行输出的状态。"""
    out = []
    for req in reqs:
        best = inspect(req, (), docs, question)
        for i, part in enumerate(parts):
            calc = part.calculation
            if (calc and calc.operation == req.metric and req.metric in RATIOS
                    and part.generated.operands[0].company == req.company
                    and req.period in ("报告期", part.generated.operands[0].period)
                    and (not req.scope or req.scope == calc.scope)):
                best = Finding(req.requirement_id, "satisfied", "系统计算", calc.evidence_ids,
                               calc.value, calc.unit, calc.scope, part.generated.operands[0].period,
                               calc.formula, i)
                break
            f = inspect(req, part.citations, docs, question)
            if f.status == "satisfied":
                if not f.value and not any(
                    set(f.evidence_ids).intersection(c.evidence_ids)
                    and relevant_topic(req.metric, c.text, question)
                    and not re.search("无法|未提供|不明确|未确认具体报表口径", c.text)
                    for c in part.generated.claims
                ):
                    continue
                best = replace(f, part=i)
                break
            if f.status in ("conflict", "ambiguous"):
                best = f
        out.append(best)
    return out
