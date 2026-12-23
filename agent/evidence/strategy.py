"""一次补检只访问一个文档。正式财务报表用精确行定位，其余交给原检索器。"""
import re
from collections import defaultdict

from agent.evidence.inventory import inventory_index
from agent.evidence.matcher import TITLE, UNIT, YEAR, metric_name
from agent.planner.priorities import INVENTORY
from rag.calculator import RATIOS
from rag.compressor import CompressedEvidence, EvidenceSpan

TABLES = {
    "利润表": {"净利润", "营业收入", "营业成本", "营业总收入", "归母净利润"},
    "资产负债表": {"总资产", "总负债", "流动资产", "流动负债",
              "所有者权益", "货币资金", "应收账款", "存货"},
    "现金流量表": {s+"活动现金流量净额" for s in ("经营", "投资", "筹资")},
}


def risk_passages(indexed):
    """优先保留同时描述风险及其管理办法的原文段落。"""
    ranked = defaultdict(list)
    for item in indexed:
        c = item.chunk
        raw = re.sub(r"\s", "", c.text)
        if ("风险" not in raw or "审计程序" in raw or len(raw) > 900
                or not re.search("风险因素|管理层讨论与分析", c.section)):
            continue
        score = 2*bool(re.search("可能面对的风险|主要风险|面临.{2,15}风险", raw))
        score += 2*bool(re.search("公司建立|应对措施|防范|风险管理|安全生产", raw))
        score += bool(re.search("公司建立|风险管理", raw))
        if score:
            ref = CompressedEvidence("E1", c.chunk_id, c.doc_id, item.doc_title, c.page,
                                     c.section, c.kind, "[E1] "+c.text, (EvidenceSpan.take(c),),
                                     1, 1., "passage", len(c.text)+6)
            ranked[c.doc_id].append((score, ref))
    return {d: [v for _, v in sorted(entries, key=lambda pair: -pair[0])[:2]]
            for d, entries in ranked.items()}


def statement_index(indexed):
    """以表题、单位、年列、数据行四个原文片段构成候选。索引不跨请求。"""
    result = defaultdict(list)
    indexed = list(indexed)
    for ref in inventory_index(indexed):
        for metric in INVENTORY:
            result[ref.doc_id, metric].append(ref)
    last = title = unit = header = None
    for item in sorted(indexed, key=lambda i: (i.doc_id, i.chunk.start)):
        c = item.chunk
        if (not last or last.doc_id != c.doc_id or last.end+1 != c.start
                or c.page-last.page not in (0, 1) or (last.section != c.section and not (
                    title and not header and c.section.startswith(last.section+" > ")
                    and c.section.endswith("财务报表")))):
            title = None
        last = c
        if "财务报告" not in c.section and not c.section.endswith("财务报表"):
            title = None
            continue
        for m in re.finditer(r"[^\n]+", c.text):
            line = m[0].strip()
            span = EvidenceSpan.take(c, m.start(), m.end())
            if TITLE.fullmatch(line):
                title, unit, header = span, None, None
                continue
            if not title or c.page-title.page > 4:
                continue
            if not header and re.match(r"^(?:20\d\d年|编制单位[：:])", line):
                continue
            if not header and not unit and UNIT.match(line) and len(UNIT.findall(line)) == 1:
                unit = span
                continue
            if (not line.startswith("|") or not line.endswith("|") or not unit
                    or UNIT.search(line) or "币种" in line):
                title = None
                continue
            cells = [s.strip() for s in line[1:-1].split("|")]
            if cells[0] == "项目":
                if header or len(YEAR.findall(line)) < 2:
                    title = None
                    continue
                header = span
                width = len(cells)
                optional = cells[1] == "附注"
                continue
            if not header or not (len(cells) == width or (
                optional and len(cells) == width-1 and c.page > header.page
            )):
                title = None
                continue
            if re.search(r"(?:利润表|资产负债表|现金流量表|[12]\d{3}年|^注[：:])", cells[0]):
                title = None
                continue
            metric = metric_name(cells[0].replace(" ", ""))
            if not any(title.text.endswith(t) and metric in ms for t, ms in TABLES.items()):
                continue
            spans = (title, unit, header, span)
            text = "[E1] " + "\n".join(s.text for s in spans)
            result[c.doc_id, metric].append(CompressedEvidence(
                "E1", c.chunk_id, c.doc_id, item.doc_title, c.page, c.section,
                "table", text, spans, 1, 1., "statement", len(text)+1))
    return result


def target(reqs, findings, question, docs, index, allow_ratios):
    gaps = [r for r, f in zip(reqs, findings, strict=True)
            if r.required and f.status in ("missing", "ambiguous", "conflict")]
    if not gaps:
        return
    priorities = {"required": 0, "supporting": 1, "optional": 2}
    gaps.sort(key=lambda r: (priorities[getattr(r, "priority", "required")],
                             r.metric not in question, r.evidence_type == "disclosure"))
    first = gaps[0]
    doc = docs[first.company][0]
    same = [r for r in gaps if r.company == first.company and r.scope == first.scope]
    metrics = tuple(dict.fromkeys(m for r in same for m in (
        RATIOS.get(r.metric, (r.metric,)) if allow_ratios else (r.metric,))))
    scope = first.scope or ""
    base = f"{first.company} {first.period} {scope}".strip()
    if first.evidence_type == "narrative":
        term = first.metric
        if "经营风险" in question and term in ("应对措施", "风险因素"):
            term = ("可能面对的风险 经营风险因素" if term == "风险因素"
                    else "为降低风险 公司建立 风险防范 应对措施")
        if re.search("原因|归因", question):
            subject = "营业收入" if "营业收入" in question else "经营活动产生的现金流量净额"
            term = subject + "变动原因说明 主要是"
        return doc, base + " " + term, ()
    # A single exact lookup, bounded to the target document and fiscal scope.
    if any((doc, m) in index for m in metrics):
        # Include adjacent requested rows in the same statement so a comparison
        # can be performed on a single identified basis.
        tables = [ms for ms in TABLES.values() if set(metrics).intersection(ms)]
        metrics = tuple(dict.fromkeys([*metrics, *(r.metric for r in reqs
                        if r.company == first.company and r.scope == first.scope
                        and any(r.metric in ms for ms in tables))]))
        return doc, base+" 财务报表 "+"、".join(metrics), metrics
    hint = next((t for t, ms in TABLES.items() if first.metric in ms), "主要财务指标")
    if hint == "资产负债表":
        hint = "资产质量分析 负债结构 金额"
    return doc, base+" "+hint+" "+"、".join(metrics[:4]), ()


def batch_targets(reqs, findings, question, docs, index, allow_ratios):
    """只读一次首轮快照，按公司和口径分组，优先处理必需缺口多的组。"""
    groups = {}
    for r, f in zip(reqs, findings, strict=True):
        if len(docs.get(r.company, ())) == 1:
            groups.setdefault((r.company, r.scope), []).append((r, f))

    def priority(group):
        return sum(r.required and f.status not in ("satisfied", "unavailable") for r, f in group)

    for group in sorted(groups.values(), key=priority, reverse=True):
        requests, states = zip(*group, strict=True)
        action = target(requests, states, question, docs, index, allow_ratios)
        if action:
            yield action


def lookup(index, doc, metrics, scope):
    for metric in metrics:
        candidates = index.get((doc, metric), ())
        selected = [e for e in candidates if not scope or e.spans[0].text.startswith(scope)]
        # Unspecified: explicitly identify the consolidated view if available.
        consolidated = [e for e in selected if e.spans[0].text.startswith("合并")]
        yield from consolidated or selected
