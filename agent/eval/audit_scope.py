"""对已归档的分析要点重放最新口径校验，不重写原始答案或再次调用模型。"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from agent.executor.scope import guard
from agent.executor.worker import merge_context
from rag.compressor import CompressedEvidence, EvidenceSpan
from rag.generator import Claim, GeneratedAnswer, Status
from rag.result import RAGResult, RAGTrace
from rag.router import Task


def restore(e):
    return CompressedEvidence(**{**e, "spans": tuple(EvidenceSpan(**s) for s in e["spans"])})


def audit(row, plan):
    refs = {e["evidence_id"]: restore(e) for e in row["citations"]}
    changes = []
    retained = set()
    useful = 0
    for t, spec in zip(row["tasks"], plan["tasks"], strict=True):
        scopes = {r["scope"] for r in plan["evidence_requirements"]
                  if r["requirement_id"] in spec["evidence_ids"] and r["scope"]}
        cited = set()
        for part in t["results"]:
            if not part["claims"]:
                cited.update(part["citation_map"].values())
                continue
            claims = part["claims"]
            for i, claim in enumerate(claims):
                ids = claim["evidence_ids"]
                sources = [replace(refs[k], evidence_id=f"E{n+1}") for n, k in enumerate(ids)]
                ctx = merge_context("audit", [sources])
                local = Claim(claim["text"], tuple(e.evidence_id for e in ctx.evidences))
                answer = GeneratedAnswer(Status.ANSWERED, (local,), citations=ctx.evidences)
                result = RAGResult("audit", Task.ANALYSIS, answer, RAGTrace())
                if guard(result, ctx, scopes).generated.claims:
                    cited.update(ids)
                else:
                    changes.append(dict(task=t["task_id"], claim_index=i, references=ids))
        if cited:
            useful += 1
            retained.update(cited)
    return dict(id=row["id"], workers=row["workers"], filtered=changes,
                retained_tasks=useful, retained_refs=len(retained))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    plans = {p["id"]: p["planning"]["plan"] for p in map(
        json.loads, (out/"plans.jsonl").read_text(encoding="utf8").splitlines()
    )}
    results = (out/"results.jsonl").read_text(encoding="utf8").splitlines()
    rows = [audit(r, plans[r["id"]]) for r in map(json.loads, results) if r.get("tasks")]
    with (out/"scope_audit.json").open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2)
    print([r for r in rows if r["filtered"]])
