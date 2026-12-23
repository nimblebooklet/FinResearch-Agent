"""自动进入生产图。按原样保留每次执行、错误与未完成题。"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from agent.eval.eval_e2e import OUT, ROOT, SingleAgent, cases, load_settings, read, save
from agent.eval.score_e2e import evaluate

DEST = ROOT/"results"/"accuracy_v1"


def grade_gap(row, case):
    answer = row.get("answer", "")
    status = case["expected"]
    if not (row["status"] == status and case["need"] in answer
            and row["trace"]["verified"] and "请" in answer and not row.get("calculation")):
        return False
    if status == "insufficient":
        return not row["citations"] and not row["claims"] and not row["operands"]
    if status == "ambiguous":
        return all(s in answer for s in ("合并", "母公司")) and len(row["citations"]) >= 2
    return (case["value"] in answer and "2024" in answer and "未找到" in answer
            and any(case["value"] in s["text"] for c in row["citations"] for s in c["spans"]))


def run(folder):
    original = read(OUT/"freeze.json")
    digests = {k: hashlib.sha256((ROOT/k).read_bytes()).hexdigest()
               for k in [*original, "score_e2e.py", "gaps.jsonl", "eval_accuracy.py"]}
    if not original.items() <= digests.items():
        raise ValueError("原评测依据已改变")
    folder.mkdir(parents=True, exist_ok=True)
    freeze = folder/"freeze.json"
    if not freeze.exists():
        save(freeze, digests)
    if read(freeze) != digests:
        raise ValueError("评测文件发生变化")
    settings = load_settings()
    gaps = [json.loads(line) for line in (ROOT/"gaps.jsonl").read_text(encoding="utf8").splitlines()]
    for kind in ("full", "gaps"):
        (folder/kind).mkdir(exist_ok=True)

    def execute(job):
        kind, i, case = job
        path = folder/kind/f"{i:02}.json"
        if path.exists():
            return
        start = perf_counter()
        try:
            data = SingleAgent.from_settings(settings).ask(case["query"]).to_dict()
        except Exception as exc:
            data = dict(query=case["query"], status="error", error=type(exc).__name__)
        data["wall_ms"] = round((perf_counter()-start)*1000)
        save(path, data)
        print(kind, i, data["status"], data.get("error", ""), flush=True)

    jobs = [("full", c["id"], c) for c in cases()]
    jobs.extend(("gaps", i, c) for i, c in enumerate(gaps, 1))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(execute, jobs))
    result = evaluate(folder, "full")
    checks = {i: grade_gap(read(folder/"gaps"/f"{i:02}.json"), c)
              for i, c in enumerate(gaps, 1)}
    print(result["totals"], "gaps", sum(checks.values()))
    for name, data in [("full_final", result), ("gap_scores", checks)]:
        if not (folder/f"{name}.json").exists():
            save(folder/f"{name}.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=type(DEST), default=DEST)
    run(parser.parse_args().out)
