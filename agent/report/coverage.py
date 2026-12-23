"""按原问逐公司、期间及口径检查。仅回填已引用且能独立定位的原文数值。"""
import re
from itertools import product
from types import SimpleNamespace as NS

from agent.evidence.checker import choose
from agent.planner.domain import GROWTH, NARRATIVE
from agent.planner.priorities import requested
from agent.report.renderer import safe
from agent.report.schema import Item


def requirements(plan):
    goals = plan.get("requested_metrics") or requested(plan["original_query"])
    if not goals:
        goals = list(dict.fromkeys(r["metric"] for r in plan["evidence_requirements"]
                                  if r["required"] and not r["comparison"]))
    query = re.sub("归属于母公司(?:所有者|股东)的净利润", "归母净利润", plan["original_query"])
    scopes = [s for s in ("合并", "母公司") if s in query] or [""]
    return product(plan["companies"], plan["periods"], scopes, goals)


def blocked(key, conflicts):
    company, period, scope, metric = key
    return any((company, p, s, metric) in conflicts
               for p in (period, "报告期") for s in (scope, ""))


def reconcile(plan, refs, items, gaps, conflicts):
    coverage = []
    for company, period, scope, metric in requirements(plan):
        if metric in GROWTH:
            metric = GROWTH[metric]+"同比增长率"
        docs = plan["document_ids"].get(company, [])
        key = company, period, scope, metric
        label = f"{company} {period} {scope}{metric}"
        need = NS(company=company, period=period, scope=scope, metric=metric)
        matches = [it.id for it in items.values()
                   if it.company == company and it.metric == metric
                   and (period == "报告期" or period == it.period)
                   and (not scope or it.scope == scope)]
        state = "verified" if matches else "missing"
        if not docs:
            state = "missing_document"
        elif blocked(key, conflicts):
            state = "conflict"
        elif not matches and metric not in NARRATIVE and not metric.endswith("同比增长率"):
            op, issue = choose(need, [ref for ref in refs.values() if ref.doc_id in docs])
            if issue:
                state = issue
            elif op and blocked((company, op.period, op.scope, metric), conflicts):
                state = "conflict"
            elif op:
                eid = f"F{len(items)+1}"
                while eid in items:
                    eid += "0"
                owner = next((t["task_id"] for t in plan["tasks"]
                              if metric in t["metrics"]), plan["tasks"][0]["task_id"])
                items[eid] = Item(eid, owner, company, op.period, op.scope, metric,
                                  op.value, op.unit, op.evidence_ids)
                matches, state = [eid], "recovered"
                gaps[:] = [s for s in gaps if s != label+"未核实"]
        if state in ("ambiguous", "conflict"):
            gaps.append(label+"存在口径歧义或数值冲突，未采用。请补充报表原页与口径说明。")
        elif state == "missing" and not any(label+"未核实" in s for s in gaps):
            gaps.append(label+"未核实")
        coverage.append(dict(company=company, period=period, scope=scope, metric=metric,
                             status=state, items=matches))
    return coverage


def check_render(pack, markdown):
    """实际显示的每个数值或摘录必须与全部引用同一行。"""
    body = markdown.partition("## 研究局限")[0].splitlines()
    for item in pack.items.values():
        token = item.value+item.unit if item.value else safe(item.quote)
        fields = [item.company, item.metric, token, *(f"[{k}]" for k in item.refs)]
        if item.value:
            fields.extend([item.period, item.scope])
        if not any(all(s in line for s in fields) for line in body):
            return False
    return True
