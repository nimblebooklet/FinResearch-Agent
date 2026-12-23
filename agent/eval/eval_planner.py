"""独立规划评测。仅评估 Planner，不触发 ReAct 或报告撰写。"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.planner.planner import Planner
from agent.router.rules import rules
from agent.router.schema import RouterInput
from config.settings import load_settings


def score(case, result):
    plan = result.plan
    tasks = plan.tasks if plan else []
    dims = {t.dimension for t in tasks}
    metrics = {e.metric for e in plan.evidence_requirements} if plan else set()
    missed = case["missing"]
    gap_ok = not missed or (missed in result.message if not plan
                            else plan.document_ids.get(missed) == [])
    ids = {t.task_id for t in tasks}
    levels = {k: i for i, b in enumerate(plan.batches) for k in b} if plan else {}
    dag = set(levels) == ids and all(
        levels.get(d, 99) < levels[t.task_id] for t in tasks for d in t.depends_on
    )
    budget = (len(tasks) <= 6 and sum(len(t.queries) for t in tasks) <= 16
              and all(len(t.queries) <= 4 for t in tasks) and max(levels.values(), default=0) < 3)
    allowed = {"search_documents", "get_evidence", "calculate_financial"}
    legal = all(set(t.suggested_tools) <= allowed for t in tasks)
    return dict(status_ok=result.status == case["status"], gap_ok=gap_ok, dag=dag,
                budget=budget, legal=legal,
                missed_dims=sorted(set(case["dimensions"])-dims),
                missed_metrics=sorted(set(case["metrics"])-metrics))


def evaluate(case, planner):
    query = case["query"]
    audit = []
    decision = rules(RouterInput(query, mode="deep"))
    result = planner.run(query, decision, audit=audit)
    return {**case, "score": score(case, result), "raw": audit, "result": result.model_dump()}


def summarize(rows):
    expected = [r for r in rows if r["status"] == "planned"]
    plans = [r for r in rows if r["result"]["plan"]]

    def coverage(key, missed):
        total = sum(len(r[key]) for r in rows)
        return [total-sum(len(r["score"][missed]) for r in rows), total]

    return {
        "total": len(rows), "status_correct": sum(r["score"]["status_ok"] for r in rows),
        "valid_plans": [sum(r["score"]["status_ok"] for r in expected), len(expected)],
        "dimensions": coverage("dimensions", "missed_dims"),
        "evidence": coverage("metrics", "missed_metrics"),
        "gap_errors": sum(not r["score"]["gap_ok"] for r in rows),
        "invalid_dag": sum(not r["score"]["dag"] for r in plans),
        "over_budget": sum(not r["score"]["budget"] for r in plans),
        "illegal_tools": sum(not r["score"]["legal"] for r in plans),
        "calls": sum(r["result"]["calls"] for r in rows),
        "tokens": sum(r["result"]["tokens"] for r in rows),
        "mean_ms": round(sum(r["result"]["elapsed_ms"] for r in rows)/len(rows), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    planner = Planner.from_settings(load_settings())
    cases = Path(__file__).with_name("planning_cases.jsonl").read_text(encoding="utf8")
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool, (out/"results.jsonl").open(
        "x", encoding="utf8"
    ) as stream:
        for row in pool.map(lambda s: evaluate(json.loads(s), planner), cases.splitlines()):
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(row["id"], row["result"]["status"], row["result"]["errors"], flush=True)
    summary = json.dumps(summarize(rows), indent=2)
    (out/"summary.json").write_text(summary, encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
