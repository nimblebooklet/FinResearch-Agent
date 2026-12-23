"""补充审计，旧评分、原始回答和评测分母不变。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from agent.eval.score_evidence import FORMULAS, matches, read, score

LIMITS = {"calls": 24, "tools": 18, "searches": 12}


def assess(folder):
    summary = score(folder)
    plans = {r["id"]: r["planning"]["plan"] for r in read(folder/"plans.jsonl")}
    gold = json.loads((folder/"evidence_gold.json").read_text(encoding="utf8"))
    counts, details, violations = Counter(), [], []
    for row in read(folder/"results.jsonl"):
        i = row["id"]
        plan = plans[i]
        if not plan:
            continue
        usage = row["summary"]["usage"]
        if any(usage[k] > cap for k, cap in LIMITS.items()):
            violations.append([i, row["workers"], "global"])
        for task in row["tasks"]:
            if task["usage"]["searches"] > 4 or task["usage"]["tools"] > 4:
                violations.append([i, row["workers"], task["task_id"]])
        if row["workers"] != 3:
            continue
        refs = {e["evidence_id"]: e for e in row["citations"]}
        reqs = {r["requirement_id"]: (r, gold["facts"].get(ans, ans))
                for r, ans in zip(plan["evidence_requirements"],
                                  gold["answers"][str(i)], strict=True)}
        strict = {}
        # P3/P4 任一祖先未完成，旧严格完成条件也不成立。
        tasks = {t["task_id"]: t for t in row["tasks"]}

        def original(key, tasks=tasks):
            t = tasks[key]
            return t["status"] == "completed" and all(original(p) for p in t["depends_on"])

        for spec in plan["tasks"]:
            k = spec["task_id"]
            task = tasks[k]
            needed = [rid for rid in spec["evidence_ids"] if reqs[rid][0]["required"]]
            gaps = [rid for rid in needed if not matches(
                *reqs[rid], plan, {"tasks": [task]}, refs, gold)]
            full = bool(needed) and not gaps
            strict[k] = original(k)
            within = task["usage"]["searches"] <= 2 and task["usage"]["tools"] <= 4
            parts = task["results"]
            ops = {p["calculation"]["operation"] for p in parts if p["calculation"]}
            growth = any(m.endswith("增长率") for m in spec["metrics"])
            achieved = (full and task["status"] == "completed" and bool(parts)
                        and all(p["status"] == "answered" for p in parts)
                        and (not growth or "增长率" in ops)
                        and all(plan["document_ids"].values()))
            counts["tasks"] += 1
            counts["strict_parent"] += strict[k]
            counts["strict_with_old_cap"] += strict[k] and within
            counts["legacy_cap_exceeded"] += not within
            counts["fully_covered"] += full
            counts["objective_verified"] += achieved
            details.append(dict(case=i, task=k, missing=gaps, strict_parent=strict[k],
                                old_cap=within, objective_verified=achieved,
                                formula_count=len(ops.intersection(FORMULAS))))
    return dict(counts=counts, details=details, new_budget_errors=violations,
                original_errors=summary["errors"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    result = {key: assess(folder) for key, folder in (
        ("p4_online", out.parent/"evidence_p4_v2"), ("p45", out))}
    with (out/"audit_p45.json").open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    for key, value in result.items():
        print(key, value["counts"], value["new_budget_errors"], value["original_errors"])
