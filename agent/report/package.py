"""只收录通过原文复核的披露、摘录及可复算的计算。"""
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace as NS

from agent.evidence.decision import request
from agent.evidence.excerpt import excerpt
from agent.evidence.inventory import warning
from agent.evidence.matcher import amounts, narrative
from agent.report.coverage import blocked, reconcile
from agent.report.schema import Item, Package
from rag.calculator import RATIOS, CannotCalculate, calculate, research_ratio
from rag.generator import GeneratedAnswer, Operand, Status


def supported(op, sources):
    req = NS(**op)
    return any((x.value, x.unit, x.period, x.scope) ==
               (req.value, req.unit, req.period, req.scope)
               for eid in req.evidence_ids for x in amounts(req, sources[eid]))


def confirmed(req, f, task, refs, query):
    if not refs or any(not e.spans for e in refs.values()):
        return
    op = dict(company=req.company, metric=req.metric, period=f["period"], scope=f["scope"],
              value=f["value"], unit=f["unit"], evidence_ids=f["evidence_ids"])
    if req.period not in ("报告期", op["period"]) or req.scope and req.scope != op["scope"]:
        return
    if f["formula"]:
        ops = task["results"][f["part"]]["operands"]
        if (req.metric not in RATIOS or len(ops) != 2 or any(
            o["company"] != req.company or o["scope"] != op["scope"] or o["period"] != op["period"]
            or not set(o["evidence_ids"]) <= refs.keys() or not supported(o, refs) for o in ops
        )):
            return
        answer = GeneratedAnswer(Status.ANSWERED, operands=tuple(Operand(**o) for o in ops),
                                 citations=tuple(refs.values()))
        try:
            c = research_ratio(req.metric, answer)
        except CannotCalculate:
            return
        if ((c.formula, c.value, c.unit) == (f["formula"], op["value"], op["unit"])
                and set(c.evidence_ids) == refs.keys()):
            return "C", "", tuple(ops)
    elif op["value"] and supported(op, refs):
        return "F", "", ()
    elif req.evidence_type == "narrative" and all(narrative(req, e, query) for e in refs.values()):
        quote = excerpt(req.metric, refs.values(), query)
        if quote:
            return "N", quote, ()


def growth_items(row, verified):
    """仅保留已经执行且两期数值与独立核验的事实一致的同比计算。"""
    for task in row["tasks"]:
        for part in task["results"]:
            c = part.get("calculation")
            if not c or c["operation"] != "增长率" or len(part["operands"]) != 2:
                continue
            ops = [Operand(**dict(op, evidence_ids=tuple(op["evidence_ids"])))
                   for op in part["operands"]]
            ops.sort(key=lambda o: o.period, reverse=True)
            a, b = ops
            year, prior = (o.period.rstrip("年度") for o in ops)
            if (not a.scope or not year.isdigit() or not prior.isdigit()
                    or int(year)-int(prior) != 1 or a.metric != b.metric):
                continue
            matches = []
            for op, period in zip(ops, (year, prior), strict=True):
                facts = [it for it in verified.values() if (
                    it.period == period and it.metric == op.metric and it.scope == op.scope
                    and it.value.replace(",", "") == op.value.replace(",", "")
                    and it.unit == op.unit and set(op.evidence_ids) == set(it.refs)
                )]
                if len(facts) == 1:
                    matches.append(facts[0])
            if len(matches) != 2 or matches[0].company != matches[1].company:
                continue
            ids = tuple(dict.fromkeys(a.evidence_ids + b.evidence_ids))
            refs = tuple(NS(**dict(e, spans=[NS(**s) for s in e["spans"]]))
                         for e in row["citations"] if e["evidence_id"] in ids)
            try:
                result = calculate(f"{year}年较{prior}年同比增长率",
                                   GeneratedAnswer(Status.ANSWERED, operands=tuple(ops),
                                                   citations=refs))
            except CannotCalculate:
                continue
            if (result.value, result.formula, result.unit) == (c["value"], c["formula"], c["unit"]):
                yield Item("C", task["task_id"], matches[0].company, year, a.scope,
                           a.metric+"同比增长率", result.value, result.unit, ids,
                           result.formula, operands=tuple(part["operands"]))


def package(row):
    plan = row["research_plan"]
    reqs = {r["requirement_id"]: NS(**r) for r in plan["evidence_requirements"]}
    sources = {e["evidence_id"]: e for e in row["citations"]}
    refs = {k: NS(**dict(e, spans=[NS(**s) for s in e["spans"]])) for k, e in sources.items()}
    titles = {t["task_id"]: t["title"] for t in row["tasks"]}
    order = [i for group in plan["report_outline"] for i in group["task_ids"]]
    titles = {i: titles[i] for i in [*order, *titles] if i in titles}
    gaps, found, counts = [], {}, defaultdict(int)
    unresolved = {}
    resolved = set()
    conflicts = set()
    values = defaultdict(set)
    for t in row["tasks"]:
        findings = {f["requirement_id"]: f for f in t["evidence"]}
        for rid in t["requirement_ids"]:
            req = reqs[rid]
            f = findings.get(rid, {})
            docs = plan["document_ids"].get(req.company, [])
            if f.get("status") == "conflict":
                conflicts.add((req.company, req.period, req.scope or "", req.metric))
            ids = tuple(f.get("evidence_ids", []))
            valid = None
            if f.get("status") == "satisfied" and all(
                i in refs and refs[i].doc_id in docs for i in ids
            ):
                valid = confirmed(req, f, t, {i: refs[i] for i in ids}, row["query"])
            if not valid:
                unresolved[rid] = (f"{req.company} {req.period} {req.scope or ''}{req.metric}未核实"
                                   + ("（缺少对应文档）" if not docs else ""))
                continue
            resolved.add(rid)
            kind, quote, ops = valid
            key = req.company, f["period"], f["scope"], req.metric
            if f["value"]:
                values[key].add((Decimal(f["value"].replace(",", "")), f["unit"]))
            for o in ops:
                values[o["company"], o["period"], o["scope"], o["metric"]].add(
                    (Decimal(o["value"].replace(",", "")), o["unit"]))
            if key not in found:
                counts[kind] += 1
                found[key] = Item(kind+str(counts[kind]), t["task_id"], *key,
                                  f["value"], f["unit"], ids, f["formula"], quote, ops)
    for k, v in unresolved.items():
        if k not in resolved:
            prefix = {"supporting": "计算依赖 · ", "optional": "补充项 · "}.get(
                getattr(reqs[k], "priority", "required"), "")
            gaps.append(prefix+v)
    conflicts.update(k for k in values if len(values[k]) > 1)
    items = {}
    for key, it in found.items():
        keys = [key]+[(o["company"], o["period"], o["scope"], o["metric"]) for o in it.operands]
        if any(blocked(k, conflicts) for k in keys):
            conflicts.add(key)
            gaps.append(" ".join(key)+"存在冲突，未采用")
        else:
            items[it.id] = it
    for growth in list(growth_items(row, items)):
        counts["C"] += 1
        key = "C"+str(counts["C"])
        items[key] = replace(growth, id=key)
    coverage = reconcile(plan, refs, items, gaps, conflicts)
    for eid in dict.fromkeys(i for it in items.values() for i in it.refs):
        if refs[eid].source == "inventory" and (message := warning(refs[eid])):
            gaps.append(f"{message} 见来源 {eid}。")
    for company in plan["companies"]:
        if not plan["document_ids"].get(company):
            gaps.append(company+"缺少对应文档。"+request("missing_documents"))
    missing = [s.removesuffix("未核实") for s in gaps
               if s.endswith("未核实") and not s.startswith("补充项")]
    if missing:
        gaps.append(request("partial", missing))
    if row["status"] != "completed":
        gaps.append("部分子任务未完成或仍有口径限制，仅列出已核实的结果。")
    return Package(row["query"], titles, items, list(dict.fromkeys(gaps)), sources, coverage)
