"""在一个子任务内合并首轮与至多一次补检，再统一生成，避免重复消耗模型调用。"""
import re
from dataclasses import asdict, replace
from itertools import zip_longest
from time import monotonic

from agent.evidence.checker import derive, disclosure_only, inspect
from agent.evidence.excerpt import excerpt
from agent.evidence.matcher import relevant_topic
from agent.evidence.strategy import batch_targets, lookup
from agent.executor.budget import StopWork
from rag.calculator import RATIOS, _number
from rag.generator import Claim, GeneratedAnswer, Status
from rag.generator.citation import bind_citations, evidence_index
from rag.pipeline import PipelineError
from rag.result import RAGResult, RAGTrace
from rag.router import Task


def context_note(refs, question):
    """引用管理层原文作为背景。没有报表口径的解释不满足指定口径需求。"""
    for subject in ("营业收入", "经营活动产生的现金流量净额", "营业成本"):
        if subject not in question:
            continue
        for ref in refs:
            if "管理层讨论与分析" not in ref.section:
                continue
            source = "".join(s.text for s in ref.spans).replace("\n", "")
            m = re.search(subject+r"变动原因说明[：:][^。|]{5,180}。", source)
            if m:
                claim = Claim("管理层说明（未确认具体报表口径，仅供背景参考）“"
                              + m[0]+"”", (ref.evidence_id,))
                answer = GeneratedAnswer(Status.PARTIAL, (claim,), citations=(ref,))
                return RAGResult(question, Task.ANALYSIS, answer, RAGTrace(task=Task.ANALYSIS))


def recover(pipe, task, plan, result, reqs, ctx, index, merge):
    meter = pipe.meter
    docs, question = plan.document_ids, plan.original_query
    before = [inspect(r, ctx.evidences, docs, question) for r in reqs]
    protected_ids = {eid for f in before if f.status == "satisfied"
                     for eid in f.evidence_ids}
    protected_spans = {e.spans for e in ctx.evidences if e.evidence_id in protected_ids}
    protected_requirements = [f.requirement_id for f in before if f.status == "satisfied"]
    info = result.recovery
    info.update(attempted=False, before=[snapshot(f, ctx) for f in before],
                protected_requirements=protected_requirements)
    actions = list(batch_targets(reqs, before, question, docs, index,
                                 not disclosure_only(question)))
    meter.recovery_round()
    if not actions:
        info["stop"] = "无需补检"
        return ctx
    start = monotonic()
    seen = set(task.queries)
    existing = {e.spans for e in ctx.evidences}
    batches = []
    info["actions"] = []
    for doc, query, metrics in actions:
        background = (not metrics and all(r.scope and r.evidence_type == "narrative"
                                          for r in reqs) and re.search("原因|归因", question))
        if background:
            query = re.sub(r" (?:合并|母公司) ", " ", query)
        if query in seen:
            continue
        seen.add(query)
        entry = dict(doc_id=doc, query=query)
        info["actions"].append(entry)
        try:
            meter.reserve("search_documents", tools=1)
            info["attempted"] = True
            info.setdefault("query", query)
            info.setdefault("doc_id", doc)
            if metrics:
                scope = next((s for s in ("合并", "母公司") if s in query), "")
                refs, _ = pipe.pool.get(
                    ("statement", doc, scope, metrics),
                    lambda d=doc, m=metrics, s=scope: (tuple(lookup(index, d, m, s)), None),
                    meter)
            elif ("风险" in query and index.get((doc, "风险段落"))
                  and not any(s in query for s in ("母公司", "合并"))):
                refs = index[doc, "风险段落"]
            else:
                extra, _ = pipe.retrieve(query, doc_id=doc, task="analysis")
                refs = extra.evidences
            if background:
                note = context_note(refs, question)
                if note:
                    result.parts.append(note)
                entry["outcome"] = "未定口径背景" if note else "未获得可核实原因"
                continue
            fresh = []
            for e in refs:
                if e.spans not in existing:
                    fresh.append(e)
                    existing.add(e.spans)
            if fresh:
                batches.append(fresh)
            entry["outcome"] = "新候选" if fresh else "无新增证据"
        except StopWork as exc:
            entry["outcome"] = str(exc)
            break
        except (PipelineError, ValueError) as exc:
            entry["outcome"] = type(exc).__name__
    info["elapsed_ms"] = round(1000*(monotonic()-start))
    info["stop"] = "已完成单轮补检" if info["actions"] else "查询已执行"
    if not batches:
        return ctx
    # 已验证证据优先保留，再按剩余预算轮流吸收补检候选，不能再把已满足证据挤掉。
    fresh = [ref for group in zip_longest(*batches) for ref in group if ref]
    combined = merge(ctx.query, [ctx.evidences, fresh], protected_spans=protected_spans)
    after = [inspect(r, combined.evidences, docs, question) for r in reqs]
    info["after"] = [snapshot(f, combined) for f in after]
    info["recovered"] = [a.requirement_id for b, a in zip(before, after, strict=True)
                         if b.status != "satisfied" and a.status == "satisfied"]
    info["protected_lost"] = [b.requirement_id for b, a in zip(before, after, strict=True)
                              if b.status == "satisfied" and a.status != "satisfied"]
    return combined


def snapshot(f, ctx):
    field = asdict(f)
    field["chunks"] = [e.chunk_id for e in ctx.evidences if e.evidence_id in f.evidence_ids]
    return field


def calculations(result, reqs, plan, ctx, meter):
    if disclosure_only(plan.original_query):
        return []
    derived = []
    for r in reqs:
        if r.metric not in RATIOS:
            continue
        f = inspect(r, ctx.evidences, plan.document_ids, plan.original_query)
        if f.status in ("conflict", "satisfied"):
            continue
        try:
            calc = derive(r, ctx.evidences, plan.document_ids, meter)
        except StopWork:
            result.notes.append("计算预算不足")
            break
        if calc:
            derived.append(calc)
    return derived


def contradicts(claim, operands):
    """仅比较明确共引两个已验证操作数的直接大小关系，不用舍入的比率判断。"""
    ids = set(claim.evidence_ids)
    text = re.sub(r"\s|产生的", "", claim.text)
    for a, b in (operands, operands[::-1]):
        if not (ids.intersection(a.evidence_ids) and ids.intersection(b.evidence_ids)):
            continue
        for match in re.finditer(re.escape(a.metric) + r"(高于|大于|超过|低于|小于|少于)"
                                 + r"(?:同期|当年)?" + re.escape(b.metric), text):
            years = re.findall(r"(?:19|20)\d{2}年", text[:match.start()])
            if years and years[-1][:4] != a.period[:4]:
                continue
            x, y = _number(a.value), _number(b.value)
            if x == y or (x > y) != (match[1] in ("高于", "大于", "超过")):
                return True
    return False


def supplement(result, reqs, plan, ctx, derived):
    """经验证的表格行可直接列示。公式只由计算器生成，独立绑定两个操作数。"""
    part = result.parts[0]
    question = plan.original_query
    claims = list(part.generated.claims)
    for calc in derived:
        claims = [c for c in claims if not contradicts(c, calc.generated.operands)]
    if len(claims) < len(part.generated.claims):
        result.notes.append("已移除与核实金额相矛盾的比较结论")
    # A derived value may only enter the answer through the verified calculator.
    for metric in RATIOS:
        claims = [c for c in claims if not (
            re.search(metric + r"[^。；]{0,16}\d[\d,.]*\s*[%％倍]", c.text)
            and not any(metric in s.text and re.search(r"\d", s.text)
                        for e in part.citations if e.evidence_id in c.evidence_ids
                        for s in e.spans))]
    for r in reqs:
        f = inspect(r, ctx.evidences, plan.document_ids, question)
        narrative_supported = any(
            set(f.evidence_ids).intersection(c.evidence_ids)
            and relevant_topic(r.metric, c.text, question)
            and not re.search("无法|未提供|不明确|未确认具体报表口径", c.text)
            for c in claims
        )
        if (r.evidence_type == "narrative" and f.status == "satisfied"
                and not narrative_supported):
            refs = [e for e in ctx.evidences if e.evidence_id in f.evidence_ids]
            quote = excerpt(r.metric, refs, question)
            if quote:
                label = ("经营风险" if "经营风险" in question
                         and r.metric in ("风险因素", "应对措施") else "") + r.metric
                claims.append(Claim(f"{r.company}{label}原文摘录「{quote}」",
                                    f.evidence_ids))
        if f.value:
            if not any(f.value in c.text and f.evidence_ids[0] in c.evidence_ids for c in claims):
                scope = f.scope or "原文未确认口径"
                text = f"{r.company} {f.period} {scope} {r.metric} {f.value}{f.unit}"
                claims.append(Claim(text, f.evidence_ids))
    if tuple(claims) != part.generated.claims:
        status = part.status
        if not claims:
            status = Status.INSUFFICIENT
            result.notes.append("缺少可验证的披露原文")
        elif part.status == Status.INSUFFICIENT or not set(part.generated.claims) <= set(claims):
            status = Status.PARTIAL
        answer = replace(part.generated, claims=tuple(claims), status=status)
        result.parts[0] = replace(part, generated=bind_citations(answer, evidence_index(ctx)))
    result.parts.extend(derived)
