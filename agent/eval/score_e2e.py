"""按原问题固定参考评分。语义人工复核只能否决，不能恢复自动未通过项。"""
import argparse
import re
from collections import Counter

from agent.eval.eval_e2e import OUT, ROOT, cases, read, save
from agent.eval.score_evidence import TOPICS, calculation_ok, clean, contains, matches, raw


def judge(row, spec, variant="final"):
    report = row.get("report") or {}
    answer = (report.get("draft_markdown", "") if variant == "draft" and report
              else row.get("answer", ""))
    trace = row.get("trace", {})
    refs = {e["evidence_id"]: e for e in row.get("citations", [])}
    ok = row["status"] != "error" and trace.get("verified", False)
    route = trace.get("route") == spec["route"]
    points, issues = [], []
    if not ok:
        issues.append("执行或校验失败")
    if not route:
        issues.append("路由")
    if spec["route"] == "fast":
        part = row
        for value in [spec["amount"], spec["prior"]]:
            if value:
                points.append(contains(clean(answer), value) and any(
                    e["page"] == spec["page"] and contains(raw(e), value)
                    and spec["scope"] in raw(e) and spec["unit"] in raw(e)
                    and f"[{eid}]" in answer for eid, e in refs.items()))
        if spec["growth"]:
            points.append(bool(part.get("calculation") and calculation_ok(part, refs)
                               and part["calculation"]["value"] == spec["growth"]))
        if row["status"] != "answered" or spec["scope"] not in answer:
            issues.append("事实或计算未完成")
    else:
        if spec["missing"]:
            missing = "缺少|不足|无法|未找到|未收录|没有|未提供|未检索|未命中|缺失|未匹配到文档"
            points.append(bool("五粮液" in answer and re.search(missing, answer)))
        if spec["points"]:
            if not all(s in answer for s in ("## 摘要", "## 来源", "## 分析")):
                issues.append("报告格式")
            for r in spec["points"]:
                target = r["target"]
                if not target:
                    points.append(bool(re.search(r"净利率.{0,30}(?:未|缺|无法)|(?:未|缺|无法).{0,30}净利率",
                                                 answer)))
                    continue
                # 以实际展示的陈述和实际引用评分，不能命中隐藏的子任务内容。
                shown = []
                for line in answer.splitlines():
                    ids = [k for k in re.findall(r"\[([GE]\d+)\]", line) if k in refs]
                    if ids and not line.startswith("- [G"):
                        shown.append(dict(text=line, evidence_ids=ids))
                plan = {"document_ids": {r["company"]: [
                    e["doc_id"] for e in refs.values() if r["company"][:2] in e["doc_title"]
                    or (r["company"] == "贵州茅台" and "茅台" in e["doc_title"])]}}
                parts = [dict(calculation=None, claims=shown, operands=[])]
                for task in row.get("tasks", []):
                    for p in task["results"]:
                        c = p["calculation"]
                        if c and c["operation"] == r["metric"] and any(
                            c["formula"] in line and c["value"]+c["unit"] in line
                            and all(f"[{eid}]" in line for eid in c["evidence_ids"])
                            for line in answer.splitlines()
                        ):
                            parts.append(dict(p, claims=[]))
                view = {"tasks": [{"requirement_ids": [r["requirement_id"]], "results": parts}]}
                gold = {"facts": {"target": target}}
                hit = matches(r, target, plan, view, refs, gold)
                if target.startswith("@"):
                    hit = hit and bool(re.search(TOPICS[target], answer))
                points.append(hit)
        if report and report["mode"] == "fallback":
            issues.append("降级")
    if not points or not all(points):
        issues.append("必需要点")
    if re.search(r"\[(?:G|E)\d+\]", answer) and any(
        k not in refs for k in re.findall(r"\[([GE]\d+)\]", answer)
    ):
        issues.append("引用越界")
    return dict(route=route, covered=sum(points), required=len(points), issues=issues,
                automatic=not issues, status=row["status"], calls=trace.get("chat_calls", 0),
                wall_ms=row.get("wall_ms", 0))


def evaluate(out, stage, variant="final"):
    gold = read(ROOT/"e2e_gold.json")["cases"]
    result = {}
    for c in cases():
        if stage == "holdout" and not c["holdout"]:
            continue
        i = str(c["id"])
        row = read(out/stage/f"{int(i):02}.json")
        if row["query"] != c["query"]:
            raise ValueError(i)
        result[i] = judge(row, gold[i], variant)
    totals = Counter()
    for record in result.values():
        for k in ("route", "automatic", "covered", "required", "calls", "wall_ms"):
            totals[k] += record[k]
    return {"n": len(result), "totals": totals, "cases": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "paired", "holdout"])
    args = parser.parse_args()
    for v in (["draft", "final"] if args.stage == "paired" else ["final"]):
        data = evaluate(OUT, args.stage, v)
        save(OUT/f"{args.stage}_{v}.json", data)
        print(args.stage, v, data["totals"])
