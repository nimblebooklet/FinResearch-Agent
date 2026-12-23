"""只读检查存档，单列排版影响、任务状态和报告调用，不回写成绩。"""
import re
from collections import Counter

from agent.eval.eval_e2e import OUT, ROOT, read
from agent.eval.score_e2e import evaluate, judge
from agent.report.package import package


def audit(stage):
    result = evaluate(OUT, stage)
    assert result == read(OUT/f"{stage}_final.json")
    gold = read(ROOT/"e2e_gold.json")["cases"]
    count = Counter()
    modes = Counter()
    for i, score in result["cases"].items():
        path = f"{int(i):02}.json"
        row = read(OUT/stage/path)
        if stage == "paired":
            base = read(OUT/"baseline"/path)
            for key in ("query", "tasks", "citations", "research_plan", "status", "summary"):
                assert row.get(key) == base.get(key)
        count["completed_pass"] += score["automatic"] and row["status"] in (
            "completed", "answered", "missing_documents")
        normalized = re.sub(r"\n算式 ", " 算式 ", row["answer"])
        count["layout_coverage"] += judge(dict(row, answer=normalized), gold[i])["covered"]
        rep = row.get("report")
        if not rep:
            continue
        modes[rep["mode"]] += 1
        count.update({
            k: rep["usage"][k] for k in ("calls", "tokens", "unknown_usage")})
        count["rejected"] += rep["rejected"]
        count["report_wall_ms"] += row["wall_ms"] if stage == "paired" else sum(
            x["elapsed_ms"] for x in row["trace"]["steps"]
            if x["node"] in ("write_report", "verify_report"))
        count["reports"] += 1
        count["report_pass"] += score["automatic"]
        refs = {e["evidence_id"]: e for e in row["citations"]}
        ids = set(re.findall(r"\[(G\d+)\]", row["answer"]))
        assert ids <= refs.keys() and all(refs[k]["spans"] for k in ids)
        count["refs"] += len(ids)
        for key in rep["evidence"]:
            count[key[0]] += 1
        if i == "23":
            print("post-check", [x.quote[:45] for x in package(row).items.values() if x.quote])
    print(stage, result["totals"], modes, count)


if __name__ == "__main__":
    for name in ("baseline", "paired", "holdout"):
        audit(name)
