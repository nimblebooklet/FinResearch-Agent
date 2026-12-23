"""同一组人工核对的参考值复评 P3/P4，不读取生产 checker 的判定来打覆盖分。"""
import argparse
import json
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from agent.eval.eval_evidence import BASE, ROOT
from agent.eval.score_executor import summarize

TOPICS = {
    "@现金流原因": r"销售商品收到的现金|归集.*资金",
    "@收入原因": r"销量增加|销售价格调整",
    "@风险": r"宏观经济|安全风险|舆情|环境保护|毛利率降低|存货跌价|制程|行业周期",
    "@措施": r"隐患整改|风险防范|合规管理|供应商考核|优化了?产品结构|存货管理制度|风险控制",
    "@规划": r"十四五|发展战略|发展规划|经营计划",
    "@业务": r"茅台酒及系列酒|茅台酒和系列酒",
}
UNITS = {"存货周转率": "次", "应收账款周转率": "次", "流动比率": "倍", "净现比": "倍"}
FORMULAS = {
    "净现比": ("经营活动现金流量净额", "净利润"),
    "资产负债率": ("总负债", "总资产"),
    "毛利率": ("营业收入", "营业成本"),
    "流动比率": ("流动资产", "流动负债"),
}


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def clean(s):
    return re.sub(r"[\s,，]", "", s).replace("％", "%")


def raw(ref):
    return clean("\n".join(s["text"] for s in ref["spans"]))


def contains(text, number):
    return re.search(r"(?<![\d.+-])"+re.escape(number)+r"(?![\d.])", text) is not None


def correct_scope(claim, target, number, gold):
    # Gold pairs are ordered consolidated, parent. A claim may leave scope
    # unknown but cannot attribute the parent amount to the group or vice versa.
    if "|" not in target or target not in gold["facts"].values():
        return True
    asserted = set(re.findall(r"(?:合并|母公司)(?=口径|利润表|现金流量表|资产负债表)",
                              re.split(r"未标明|未明确|未确认|无法确认", claim)[0]))
    return not asserted or ("合并", "母公司")[target.split("|").index(number)] in asserted


def calculation_ok(part, refs):
    calc = part["calculation"]
    ops = part["operands"]
    if len(ops) != 2:
        return False
    a, b = ops
    if (not a["scope"] or a["scope"] != b["scope"] or a["company"] != b["company"]
            or a["unit"] != b["unit"] or not a["unit"]):
        return False
    for op in ops:
        if not any(contains(raw(refs[i]), clean(op["value"])) and op["unit"] in raw(refs[i])
                   and op["scope"] in raw(refs[i]) and op["period"].rstrip("年度") in raw(refs[i])
                   for i in op["evidence_ids"]):
            return False
    x, y = (Decimal(clean(o["value"])) for o in ops)
    name = calc["operation"]
    if name == "增长率":
        if a["metric"] != b["metric"] or a["period"] == b["period"]:
            return False
        if a["period"] < b["period"]:
            x, y = y, x
        value = (x-y)*100/y
    else:
        if (a["period"] != b["period"] or (a["metric"], b["metric"]) != FORMULAS.get(name)):
            return False
        value = (x-y)*100/x if name == "毛利率" else x/y*(100 if name == "资产负债率" else 1)
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal(calc["value"])


def matches(req, target, plan, row, refs, gold):
    if not target:
        return False
    company = req["company"]
    metric = req["metric"]
    year = req["period"] if req["period"] != "报告期" else (
        "2024" if company == "贵州茅台" else "2019")
    unit = UNITS.get(metric, "%" if metric.endswith("率") else (
        "元" if company == "贵州茅台" else "万元"))
    for task in row["tasks"]:
        if req["requirement_id"] not in task["requirement_ids"]:
            continue
        for part in task["results"]:
            calc = part["calculation"]
            if (calc and calc["operation"] == metric and calc["value"] in target.split("|")
                    and calc["unit"] == unit and calculation_ok(part, refs)
                    and year in part["operands"][0]["period"]
                    and correct_scope(calc["scope"]+"口径", target, calc["value"], gold)
                    and part["operands"][0]["company"] == company
                    and (not req["scope"] or calc["scope"] == req["scope"])):
                return True
            for item in part["claims"]+part["operands"]:
                claim = clean(item.get("text", item.get("value", "")))
                for eid in item["evidence_ids"]:
                    ref = refs[eid]
                    if ref["doc_id"] not in plan["document_ids"][company]:
                        continue
                    source = raw(ref)
                    if req["scope"] and req["scope"] not in source:
                        continue
                    if target.startswith("@"):
                        if (req["period"] != "报告期" and year not in source+ref["doc_title"]):
                            continue
                        if ("审计应对" not in source and re.search(TOPICS[target], source)
                                and re.search(TOPICS[target], claim)):
                            return True
                        continue
                    if year not in source+ref["doc_title"]:
                        continue
                    if unit not in source+clean(item.get("unit", "")) and unit != "倍":
                        continue
                    for n in target.split("|"):
                        if (contains(source, n) and contains(claim, n)
                                and correct_scope(claim, target, n, gold)):
                            return True
    return False


def score(out):
    gold = json.loads((ROOT/"evidence_gold.json").read_text(encoding="utf8"))
    plans = {r["id"]: r["planning"]["plan"] for r in read(BASE/"plans.jsonl")}
    stats = summarize(out)
    if read(BASE/"plans.jsonl") != read(out/"plans.jsonl"):
        raise ValueError("研究计划发生变化")
    counts, details = Counter(), []
    for row in read(out/"results.jsonl"):
        i = row["id"]
        if row["workers"] != 3 or not plans[i]:
            continue
        plan = plans[i]
        refs = {e["evidence_id"]: e for e in row["citations"]}
        counts["parallel_ms"] += row["summary"]["elapsed_ms"]
        for t in row["tasks"]:
            for part in t["results"]:
                if part["calculation"]:
                    counts["calculations"] += 1
                    counts["verified_calculations"] += int(calculation_ok(part, refs))
            rec = t.get("recovery", {})
            if rec.get("attempted"):
                counts["attempts"] += 1
                counts["effective"] += bool(rec.get("recovered"))
                counts["supplement_ms"] += rec["elapsed_ms"]
        reqs = plan["evidence_requirements"]
        for req, ans in zip(reqs, gold["answers"][str(i)], strict=True):
            rid = req["requirement_id"]
            ok = matches(req, gold["facts"].get(ans, ans), plan, row, refs, gold)
            counts["all"] += 1
            counts["available"] += int(ans is not None)
            counts["covered"] += ok
            snapshots = [t.get("recovery", {}) for t in row["tasks"] if rid in t["requirement_ids"]]
            findings = [f for t in row["tasks"] for f in t.get("evidence", [])
                        if f["requirement_id"] == rid]
            first = [f for rec in snapshots for f in rec.get("before", [])
                     if f["requirement_id"] == rid]
            initial = bool(first and first[0]["status"] == "satisfied")
            counts["checked_first"] += bool(first)
            counts["first_satisfied"] += initial
            counts["checker_final"] += any(f["status"] == "satisfied" for f in findings)
            if first and not initial and ans:
                counts["first_gaps"] += 1
                counts["recovered_verified"] += ok and any(
                    rid in rec.get("recovered", ()) for rec in snapshots)
            details.append(dict(case=i, requirement=rid, metric=req["metric"], covered=ok,
                                available=bool(ans), initial=initial if first else None))
    stats.update(evidence=counts, details=details)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    report = {name: score(path) for name, path in (("baseline", BASE), ("current", output))}
    with (output/"summary.json").open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for name, data in report.items():
        print(name, data["tasks"], data["evidence"], data["errors"])
