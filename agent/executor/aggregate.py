"""只在任务全部结束后分配引用编号，避免完成顺序影响结果。"""

import re
from dataclasses import asdict, replace

from agent.evidence.schema import Finding
from agent.executor.schema import ResearchResult


def aggregate(plan, results, summary):
    registry, records = {}, []
    lines = ["研究结果（分任务汇总，尚未撰写完整报告）"]
    for task, result in zip(plan.tasks, results, strict=True):
        if task.task_id != result.task_id:
            raise ValueError("任务顺序错误")
        lines.append(f"\n{task.task_id} {task.title}  [{result.status}]")
        parts = []
        for p in result.parts:
            mapping = {}
            for e in p.citations:
                if not e.spans:
                    raise ValueError("引用缺少原文")
                key = (e.doc_id, e.spans)
                if key not in registry:
                    gid = f"G{len(registry)+1}"
                    text = e.text.replace(f"[{e.evidence_id}]", f"[{gid}]", 1)
                    registry[key] = replace(e, evidence_id=gid, text=text)
                mapping[e.evidence_id] = registry[key].evidence_id

            def remap(item, mapping=mapping):
                return replace(item, evidence_ids=tuple(mapping[x] for x in item.evidence_ids))

            def clean(text, mapping=mapping):
                return re.sub(r"(?<![a-zA-Z])E[1-9]\d*(?![a-zA-Z0-9])",
                              lambda m: mapping.get(m[0], "未引用材料"), text)

            generated = replace(
                p.generated, citations=(),
                claims=tuple(replace(remap(x), text=clean(x.text)) for x in p.generated.claims),
                operands=tuple(remap(x) for x in p.generated.operands),
                limitations=tuple(clean(x) for x in p.generated.limitations),
            )
            mapped = replace(p, generated=generated,
                             calculation=remap(p.calculation) if p.calculation else None,
                             scoped_calculations=tuple(remap(x) for x in p.scoped_calculations))
            data = mapped.to_dict()
            for key in ("citations", "trace", "query"):
                del data[key]
            data["citation_map"] = mapping
            parts.append(data)
            lines.append(mapped.answer)
        lines.extend(result.notes)
        findings = result.findings or [
            Finding(i, "unavailable" if any("缺少材料" in n for n in result.notes) else "missing",
                    "、".join(result.notes) or "未执行") for i in task.evidence_ids]
        evidence = []
        for finding in findings:
            row = asdict(finding)
            row["evidence_ids"] = [parts[finding.part]["citation_map"][eid]
                                   for eid in finding.evidence_ids]
            evidence.append(row)
        records.append(dict(**result.trace(), title=task.title, depends_on=task.depends_on,
                            requirement_ids=task.evidence_ids, results=parts, evidence=evidence,
                            recovery=result.recovery, dependencies=result.dependencies))
    lines.extend(plan.limitations)
    if all(r.status == "completed" for r in results):
        status = "completed"
    elif any(r.useful for r in results):
        status = "partial"
    elif any(r.status == "insufficient" for r in results):
        status = "insufficient"
    else:
        status = "error"
    summary.update(tasks=[r.trace() for r in results], citations=len(registry),
                   useful=sum(r.useful for r in results))
    return ResearchResult(plan.plan_id, status, records, tuple(registry.values()),
                          summary, plan.limitations, "\n".join(lines))


def validate(result, plan):
    refs = {r.evidence_id: r for r in result.citations}
    docs = {d for ids in plan.document_ids.values() for d in ids}
    if len(refs) != len(result.citations) or any(
        not e.spans or e.doc_id not in docs for e in refs.values()
    ):
        return False
    found = set()
    if [t["task_id"] for t in result.tasks] != [t.task_id for t in plan.tasks]:
        return False
    for task in result.tasks:
        if [f["requirement_id"] for f in task["evidence"]] != task["requirement_ids"]:
            return False
        for f in task["evidence"]:
            if f["status"] == "satisfied" and (
                not f["evidence_ids"] or f["part"] >= len(task["results"])
                or not set(f["evidence_ids"]) <= set(
                    task["results"][f["part"]]["citation_map"].values())
            ):
                return False
        for part in task["results"]:
            items = [*part["claims"], *part["operands"], *part["scoped_calculations"]]
            if part["calculation"]:
                items.append(part["calculation"])
            for item in items:
                ids = item["evidence_ids"]
                if not ids or not set(ids) <= refs.keys() or not set(ids) <= set(
                    part["citation_map"].values()
                ):
                    return False
                found.update(ids)
    return found == refs.keys()
