"""回放第 8 题的已引用证据、生成结论和依赖。没有重调模型或重做检索。"""
import argparse
import json
import re
from pathlib import Path

from agent.eval.score_evidence import calculation_ok, read
from agent.evidence.checker import audit
from agent.evidence.recovery import calculations, supplement
from agent.executor.aggregate import aggregate, validate
from agent.executor.budget import Budget, Limits
from agent.executor.schema import TaskResult
from agent.executor.scope import guard
from agent.planner.schema import ResearchPlan
from config.settings import load_settings
from rag.compressor import CompressedContext, CompressedEvidence, EvidenceSpan
from rag.generator import Claim, GeneratedAnswer, Status
from rag.generator.citation import bind_citations, evidence_index
from rag.result import RAGResult, RAGTrace
from rag.retriever import load_chunks
from rag.router import Task


def replay(path):
    row, = [r for r in read(path/"results.jsonl") if r["id"] == 8 and r["workers"] == 3]
    plan = ResearchPlan.model_validate(
        next(r["planning"]["plan"] for r in read(path/"plans.jsonl") if r["id"] == row["id"]))
    chunks = {item.chunk.chunk_id: item.chunk for item in load_chunks(load_settings().index_dir)}
    by_id = {e["evidence_id"]: e for e in row["citations"]}
    for ref in by_id.values():
        for span in ref["spans"]:
            c = chunks[span["chunk_id"]]
            if (c.doc_id != ref["doc_id"] or span["doc_id"] != c.doc_id or span["page"] != c.page
                    or not c.start <= span["start"] < span["end"] <= c.end
                    or c.text[span["start"]-c.start:span["end"]-c.start] != span["text"]):
                raise ValueError("存档原文不一致")
    tasks = {}
    for t in row["tasks"]:
        primary = t["results"][0]
        mapping = {gid: eid for part in t["results"]
                   for eid, gid in part["citation_map"].items()}
        refs = []
        for gid, eid in mapping.items():
            data = by_id[gid].copy()
            data.update(spans=tuple(EvidenceSpan(**s) for s in data["spans"]),
                        evidence_id=eid, text=data["text"].replace(f"[{gid}]", f"[{eid}]", 1))
            refs.append(CompressedEvidence(**data))
        ctx = CompressedContext(plan.original_query, tuple(refs), "\n".join(r.text for r in refs),
                                0, 0, 1., "replay", False)
        def local(match, ids=mapping):
            return ids.get(match[0], match[0])

        claims = tuple(Claim(re.sub(r"\bG\d+\b", local, c["text"]),
                             tuple(mapping[i] for i in c["evidence_ids"]))
                       for c in primary["claims"])
        raw = GeneratedAnswer(Status(primary["status"]), claims,
                              limitations=tuple(primary["limitations"]))
        part = RAGResult(ctx.query, Task.ANALYSIS, bind_citations(raw, evidence_index(ctx)),
                         RAGTrace(task=Task.ANALYSIS))
        record = TaskResult(t["task_id"], "completed", t["mode"], [guard(part, ctx, set())])
        if any(tasks[d].status != "completed" for d in t["depends_on"]):
            record.notes.append("前置任务仅部分完成")
        reqs = [r for r in plan.evidence_requirements if r.requirement_id in t["requirement_ids"]]
        reqs.sort(key=lambda r: t["requirement_ids"].index(r.requirement_id))
        derived = calculations(record, reqs, plan, ctx, Budget(Limits()).meter())
        supplement(record, reqs, plan, ctx, derived)
        record.findings = audit(reqs, record.parts, plan.document_ids, plan.original_query)
        if (record.notes or any(f.status != "satisfied" for f in record.findings)
                or any(p.status != Status.ANSWERED for p in record.parts)):
            record.status = "partial"
        tasks[record.task_id] = record
    result = aggregate(plan, list(tasks.values()), {"mode": "archived_citations_only"})
    if not validate(result, plan):
        raise ValueError("引用校验未通过")
    data = result.to_dict()
    new_refs = {r["evidence_id"]: r for r in data["citations"]}
    computed, = [p for t in data["tasks"] for p in t["results"] if p["calculation"]]
    old = row["tasks"][0]["results"][1]
    computed = json.loads(json.dumps(computed))
    if (not calculation_ok(computed, new_refs) or computed["calculation"] != old["calculation"]
            or computed["operands"] != old["operands"]
            or "现金流量净额低于净利润" in result.answer):
        raise ValueError("公式、操作数或矛盾陈述校验未通过")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    replayed = replay(out)
    with (out/"replay_case_08.json").open("x", encoding="utf8") as f:
        json.dump(replayed, f, ensure_ascii=False, indent=2)
