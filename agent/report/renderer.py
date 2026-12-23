"""报告文本和来源索引由同一份结构化结果渲染。"""
import re
from html import escape

from agent.report.prompt import label, options
from agent.report.schema import Draft


def safe(text):
    return re.sub(r"[\[\]|\\*_\x00-\x1f]", " ", escape(text, quote=False))


def fallback(pack):
    return Draft(summary=[c for _, c in options(pack)][:2], sections={})


def render(pack, draft, mode, rejected=0):
    used = {}

    def refs(ids):
        keys = dict.fromkeys(e for k in ids if k in pack.items for e in pack.items[k].refs)
        used.update(keys)
        return " ".join(f"[{e}]" for e in keys)

    def line(c):
        item = pack.items.get(c.ids[0])
        kind = "计算" if item and item.formula else "披露"
        content = safe(c.text)
        if item and item.quote:
            content += "「"+safe(item.quote)+"」"
        return f"- {kind} · {content} {refs(c.ids)}"

    companies = "、".join(dict.fromkeys(it.company for it in pack.items.values()))
    out = ["# "+safe(companies)+"财务研究报告", "", "研究问题　"+safe(pack.query),
           "", "## 摘要", ""]
    if mode == "fallback":
        out.extend(["本次使用已核实证据自动汇编，未生成完整综合分析。", ""])
    out.extend(map(line, draft.summary))
    numbers = [it for it in pack.items.values() if it.value]
    if numbers:
        out.extend(["", "## 核心财务指标", "", "| 公司、期间与口径 | 指标 | 数值 | 依据 |",
                    "|---|---|---:|---|"])
    if any(it.metric == "存货账面余额" for it in numbers):
        numbers.sort(key=lambda it: (it.company, it.period, it.scope))
    for it in numbers:
        kind = "计算" if it.formula else "披露"
        out.append(f"| {label(it)} | {it.metric} | {it.value}{it.unit} | {kind} {refs([it.id])} |")
    out.extend(["", "## 分析"])
    if any(it.metric == "存货账面余额" for it in numbers):
        out.extend(["", "存货账面余额为计提跌价准备前的金额，扣除跌价准备后得到存货账面净值。"])
    choices = options(pack)
    for task, title in pack.titles.items():
        selected = list(draft.sections.get(task, []))
        seen = {k for c in selected for k in c.ids}
        for t, c in choices:
            if t == task and c.ids[0] not in seen and (
                pack.items[c.ids[0]].quote or len(c.ids)>1 or not selected
            ):
                selected.append(c)
                seen.update(c.ids)
        if selected:
            out.extend(["", "### "+safe(title), "", *map(line, selected)])
    computed = [it for it in numbers if it.formula]
    if computed:
        out.extend(["", "## 计算明细", ""])
        for it in computed:
            ops = "、".join(o["period"].rstrip("年度")+"年"+o["metric"]+o["value"]+o["unit"]
                           for o in it.operands)
            out.append(f"- {label(it)}{it.metric}（{ops}） {it.formula} = {it.value}{it.unit} "
                       + refs([it.id]))
    out.extend(["", "## 研究局限", ""])
    out.extend("- "+safe(g) for g in pack.gaps or ["仅覆盖本次检索并核实的材料。"])
    if rejected:
        out.append("- 已剔除未通过证据校验的候选陈述。")
    out.extend(["", "## 来源", ""])
    for eid in sorted(used, key=lambda k: int(k[1:])):
        s = pack.sources[eid]
        pages = "、".join(str(n) for n in sorted({sp["page"] for sp in s["spans"]}))
        out.append(f"- [{eid}] 《{safe(s['doc_title'])}》第{pages}页 · {safe(s['section'])}")
    return "\n".join(out)
