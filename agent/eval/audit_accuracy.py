"""复核原始结果，不请求模型，不写入或改动成绩。"""
import argparse
import hashlib
import json
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from agent.eval.eval_accuracy import DEST, grade_gap
from agent.eval.eval_e2e import ROOT, cases, read
from agent.eval.score_e2e import evaluate, judge
from agent.eval.score_evidence import calculation_ok, clean, contains, raw
from config.settings import load_settings
from rag.retriever.base import load_chunks


def check_original(row, chunks):
    for ref in row.get("citations", []):
        for span in ref["spans"]:
            chunk = chunks[span["chunk_id"]]
            assert span["doc_id"] == ref["doc_id"] == chunk.doc_id
            assert span["page"] == chunk.page
            assert chunk.start <= span["start"] < span["end"] <= chunk.end
            assert chunk.text[span["start"]-chunk.start:span["end"]-chunk.start] == span["text"]


def check_calculations(row, refs):
    parts = [row] + [p for t in row.get("tasks", []) for p in t["results"]]
    checked = 0
    for part in parts:
        c = part.get("calculation")
        if c and c["formula"] in row["answer"]:
            ok = (_net_margin_ok(part, refs) if c["operation"] == "净利率"
                  else calculation_ok(part, refs))
            assert ok, (row["query"], c)
            checked += 1
    return checked


def _net_margin_ok(part, refs):
    """P5.7 新增系统计算：净利润 / 营业收入 × 100%；不改变原冻结评分定义。"""
    c, ops = part.get("calculation") or {}, part.get("operands") or []
    if len(ops) != 2 or c.get("operation") != "净利率":
        return False
    a, b = ops
    if ((a["metric"], b["metric"]) != ("净利润", "营业收入")
            or not a["scope"] or a["scope"] != b["scope"] or a["company"] != b["company"]
            or a["unit"] != b["unit"] or not a["unit"] or a["period"] != b["period"]):
        return False
    for op in ops:
        if not any(contains(raw(refs[i]), clean(op["value"])) and op["unit"] in raw(refs[i])
                   and op["scope"] in raw(refs[i])
                   and op["period"].rstrip("年度") in raw(refs[i])
                   for i in op["evidence_ids"]):
            return False
    x, y = (Decimal(clean(o["value"])) for o in ops)
    return (x / y * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal(c["value"])


def audit(folder):
    for name, value in read(folder/"freeze.json").items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == value, name
    result = evaluate(folder, "full")
    assert result == read(folder/"full_final.json")
    gold = read(ROOT/"e2e_gold.json")["cases"]
    chunks = {item.chunk.chunk_id: item.chunk for item in load_chunks(load_settings().index_dir)}
    print("Full", result["totals"])
    metrics = Counter()
    for case in cases():
        i = str(case["id"])
        row = read(folder/"full"/f"{int(i):02}.json")
        detail = result["cases"][i]
        spec = gold[i]
        refs = {e["evidence_id"]: e for e in row.get("citations", [])}
        check_original(row, chunks)
        metrics["calculations"] += check_calculations(row, refs)
        ids = set(re.findall(r"\[([EG]\d+)\]", row.get("answer", "")))
        metrics["ids"] += len(ids)
        metrics["located"] += sum(k in refs and bool(refs[k]["spans"]) for k in ids)
        if spec["route"] == "fast":
            metrics["fast_pass"] += detail["automatic"]
        if row["status"] in ("insufficient", "missing_documents") and not (
            spec.get("missing") and not spec.get("points")
        ):
            metrics["false_refusal"] += 1
        if row.get("report"):
            metrics["reports"] += 1
            metrics["report_pass"] += detail["automatic"]
            metrics["fallback"] += row["report"]["mode"] == "fallback"
        metrics["completed_pass"] += detail["automatic"] and row["status"] in (
            "completed", "answered", "missing_documents")
        if not detail["automatic"]:
            missed = [r["metric"] for r in spec.get("points", [])
                      if not judge(row, dict(spec, points=[r]))["covered"]]
            print("Missing", i, row["status"], detail["issues"], missed)
    print(metrics)
    scores = read(folder/"gap_scores.json")
    for i, line in enumerate((ROOT/"gaps.jsonl").read_text(encoding="utf8").splitlines(), 1):
        row = read(folder/"gaps"/f"{i:02}.json")
        check_original(row, chunks)
        case = json.loads(line)
        assert row["query"] == case["query"] and grade_gap(row, case) == scores[str(i)]
        if not scores[str(i)]:
            print("Gap", i, row["status"], case["expected"])
    print("Gaps", sum(scores.values()), len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEST)
    audit(parser.parse_args().out)
