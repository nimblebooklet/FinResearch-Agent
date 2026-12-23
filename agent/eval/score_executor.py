"""只读复核执行结果。原文定位及绑定有效不能替代结论语义审查。"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from config.settings import load_settings
from rag.retriever import load_chunks


def check_row(row, plan, chunks):
    errors = []
    tasks = {t["task_id"]: t for t in row["tasks"]}
    specs = plan["tasks"]
    if list(tasks) != [t["task_id"] for t in specs] or len(row["tasks"]) != len(specs):
        errors.append("任务遗漏、重复或乱序")
    summary = row["summary"]
    limits, usage = summary["limits"], summary["usage"]
    for k in ("calls", "tools", "searches"):
        actual = sum(t["usage"][k] for t in tasks.values())
        if k == "calls":
            actual += summary["prior_calls"]
        if actual != usage[k] or actual > limits[k]:
            errors.append("超预算或用量不一致 " + k)
    events = []
    docs = {d for ids in plan["document_ids"].values() for d in ids}
    refs = {e["evidence_id"]: e for e in row["citations"]}
    if len(refs) != len(row["citations"]):
        errors.append("全局引用编号重复")
    valid = set()
    for key, ref in refs.items():
        if ref["doc_id"] not in docs or not ref["spans"] or not re.fullmatch(r"G[1-9]\d*", key):
            errors.append("引用超出范围 " + key)
            continue
        for span in ref["spans"]:
            c = chunks.get(span["chunk_id"])
            a, b = span["start"], span["end"]
            if not (c and c.page == span["page"] and c.doc_id == span["doc_id"] == ref["doc_id"]
                    and c.start <= a < b <= c.end and c.text[a-c.start:b-c.start] == span["text"]):
                errors.append("原文定位不一致 " + key)
                break
        else:
            valid.add(key)
    used = set()
    useful = 0
    for spec in specs:
        t = tasks[spec["task_id"]]
        if t["usage"]["tools"] > 4 or t["usage"]["searches"] > 2:
            errors.append("子任务超预算")
        a, b = t["start_ms"], t["end_ms"]
        if a is not None:
            if a < b:
                events.extend([(a, 1), (b, -1)])
            for d in spec["depends_on"]:
                parent = tasks[d]
                if parent["status"] not in ("completed", "partial") or parent["end_ms"] > a:
                    errors.append("依赖未满足 " + d)
        ids = set()
        for p in t["results"]:
            items = p["claims"] + p["operands"] + p["scoped_calculations"]
            if p["calculation"]:
                items.append(p["calculation"])
            for item in items:
                links = set(item["evidence_ids"])
                if not links or not links <= valid or not links <= set(p["citation_map"].values()):
                    errors.append("引文绑定错误 " + t["task_id"])
                ids.update(links)
        if ids and ids <= valid and t["status"] in ("completed", "partial"):
            useful += 1
        used.update(ids)
    if used != set(refs):
        errors.append("全局引用与使用集合不符")
    active = 0
    for _, delta in sorted(events):
        active += delta
        if active > row["workers"]:
            errors.append("并发越界")
    return dict(id=row["id"], workers=row["workers"], useful=useful,
                valid_refs=len(valid), refs=len(refs), errors=errors)


def summarize(out):
    def load(name):
        return [json.loads(s) for s in (out/name).read_text(encoding="utf8").splitlines()]

    plans = {r["id"]: r for r in load("plans.jsonl")}
    rows = load("results.jsonl")
    expected = {(r["id"], w) for r in plans.values() for w in ([1, 3] if r["benchmark"] else [3])}
    if len(plans) != 12 or len(rows) != len(expected) or {
        (r["id"], r["workers"]) for r in rows
    } != expected:
        raise ValueError("未完成 12 道研究与 3 组对照")
    chunks = {i.chunk.chunk_id: i.chunk for i in load_chunks(load_settings().index_dir)}
    checks, pairs, outcomes = [], [], Counter()
    usage, statuses = Counter(), Counter()
    for r in rows:
        plan = plans[r["id"]]["planning"]["plan"]
        if r["workers"] == 3:
            statuses[r["status"]] += 1
        if not plan:
            if r["status"] != "missing_documents":
                raise ValueError("出现意外规划失败")
            continue
        checks.append(check_row(r, plan, chunks))
        if r["workers"] == 1:
            other = next(x for x in rows if x["id"] == r["id"] and x["workers"] == 3)
            serial, parallel = r["summary"], other["summary"]
            pairs.append(dict(id=r["id"], serial_ms=serial["elapsed_ms"],
                              parallel_ms=parallel["elapsed_ms"],
                              speedup=round(serial["elapsed_ms"]/parallel["elapsed_ms"], 2),
                              serial_usage=serial["usage"], parallel_usage=parallel["usage"],
                              serial_useful=serial["useful"], parallel_useful=parallel["useful"]))
        else:
            outcomes.update(t["status"] for t in r["tasks"])
            usage.update(r["summary"]["usage"])
    primary = [c for c in checks if c["workers"] == 3]
    return dict(research=statuses, tasks=outcomes, primary_usage=usage,
                referenced_tasks=sum(c["useful"] for c in primary),
                tasks_planned=sum(outcomes.values()),
                citation_checks=[sum(c["valid_refs"] for c in primary),
                                 sum(c["refs"] for c in primary)],
                errors=[c for c in checks if c["errors"]], comparisons=pairs, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    stats = summarize(out)
    with (out/"summary.json").open("x", encoding="utf8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "checks"}, ensure_ascii=False))
