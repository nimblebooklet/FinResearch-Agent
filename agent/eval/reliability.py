"""单独验收财务口径。原始评分文件及运行器不变。"""
import argparse
import hashlib
import json
import re
from collections import Counter
from time import perf_counter

from agent.eval.audit_accuracy import audit, check_original
from agent.eval.eval_e2e import ROOT, SingleAgent, load_settings, read, save
from rag.retriever.base import load_chunks

OUT = ROOT/"results"/"reliability_v1"
BASE = OUT
QUESTIONS = ROOT/"scope_review.jsonl"


def inputs():
    for name, sha in read(BASE/"baseline_hashes.json").items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"原有文件已变化 {name}")
    if (hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()
            != (BASE/"review_sha256.txt").read_text().strip()):
        raise ValueError("新增口径题已改变")
    return [json.loads(s) for s in QUESTIONS.read_text(encoding="utf8").splitlines()]


def run():
    directory = OUT/"scope_final"
    directory.mkdir(exist_ok=True)
    agent = SingleAgent.from_settings(load_settings())
    for n, case in enumerate(inputs(), 1):
        path = directory/f"{n:02}.json"
        if path.exists():
            continue
        start = perf_counter()
        try:
            row = agent.ask(case["query"]).to_dict()
        except Exception as exc:
            row = dict(query=case["query"], status="error", error=type(exc).__name__)
        row["wall_ms"] = round((perf_counter()-start)*1000)
        save(path, row)
        print(n, row["status"], flush=True)


def scope_match(case, row):
    query, metric, value = case["query"], case["metric"], case["value"]
    if (row["query"] != query or row["status"] != "answered"
            or not row["trace"]["verified"] or not row.get("claims")):
        return False
    year = re.search(r"\d{4}", query)[0]
    company = "茅台" if "茅台" in query else "中芯"
    unit = "万元" if "万元" in query else "元"
    scope = ("合并" if metric == "归母净利润" or "合并" in query else
             "母公司" if "母公司" in query else "")
    for ref in row["citations"]:
        token = "["+ref["evidence_id"]+"]"
        raw = "".join(s["text"] for s in ref["spans"])
        if (case["page"] != ref["page"] or company not in ref["doc_title"]
                or scope not in raw or value not in raw or "单位："+unit not in raw):
            continue
        if any(all(t in line for t in (token, metric, value+unit, scope, year, company))
               for line in row["answer"].splitlines()):
            return True
    return False


def inventory_match(row):
    refs = {r["evidence_id"]: r for r in row["citations"]}
    evidence = row.get("report", {}).get("evidence", {})
    for year, amounts in read(ROOT/"review_inventory.json")["required"].items():
        for name, value in amounts.items():
            matching = [e for e in evidence.values() if e["period"] == year
                        and e["company"] == "中芯国际" and e["metric"] == name]
            if len(matching) != 1 or matching[0]["value"] != value:
                return False
            if not any(refs[i]["page"] == 319 and any(
                "合计" in s["text"] and value in s["text"] for s in refs[i]["spans"]
            ) and any(all(k in line for k in (year, name, value+"万元", f"[{i}]"))
                      for line in row["answer"].splitlines()) for i in matching[0]["refs"]):
                return False
    return True


def summarize():
    audit(OUT)
    chunks = {i.chunk.chunk_id: i.chunk for i in load_chunks(load_settings().index_dir)}
    scope = {}
    for i, case in enumerate(inputs(), 1):
        group = "scope" if OUT == BASE else "scope_final"
        row = read(OUT/group/f"{i:02}.json")
        check_original(row, chunks)
        scope[str(i)] = scope_match(case, row)
    baseline = read(OUT/"full_final.json")
    totals = Counter()
    details = {}
    for i, result in baseline["cases"].items():
        row = read(OUT/"full"/f"{int(i):02}.json")
        reviewed = result["automatic"] and (i != "5" or inventory_match(row))
        totals["reviewed_pass"] += reviewed
        for task in row.get("tasks", []):
            totals["tasks"] += 1
            totals["completed"] += task["status"] == "completed"
            for finding in task["evidence"]:
                totals["evidence"] += 1
                totals["satisfied"] += finding["status"] == "satisfied"
        coverage = row.get("report", {}).get("coverage", [])
        for entry in coverage:
            totals["requested"] += 1
            totals["supported"] += entry["status"] in ("verified", "recovered")
            totals["recovered"] += entry["status"] == "recovered"
        details[i] = dict(reviewed=reviewed, goals=len(coverage),
                          gaps=[e for e in coverage if not e["items"]])
    data = dict(totals=dict(totals), cases=details, scope=scope)
    print("Review", totals, "scope", sum(scope.values()), len(scope))
    path = OUT/"review.json"
    if path.exists():
        assert read(path) == data
    else:
        save(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-scope", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.final:
        OUT = BASE.with_name("reliability_v2")
        OUT.mkdir(exist_ok=True)
    if args.run_scope:
        run()
    else:
        summarize()
