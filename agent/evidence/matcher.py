"""按当前引用的原文行和列匹配。绝不从查询、模型文字或元数据表头获取金额。"""
import re
from dataclasses import replace

from agent.evidence import inventory
from agent.planner.priorities import INVENTORY
from rag.compressor import EvidenceSpan
from rag.generator import Operand

ALIASES = {
    "归母净利润": ("归属于母公司股东的净利润", "归属于母公司所有者的净利润",
               "归属于上市公司股东的净利润"),
    "应收账款": ("应收账款净额", "应收账款账面价值"),
    "总资产": ("资产总计", "资产总额"), "总负债": ("负债合计", "负债总额"),
    "流动资产": ("流动资产合计",), "流动负债": ("流动负债合计",),
    "所有者权益": ("股东权益总额", "所有者权益合计"),
    "研发投入": ("研发投入合计",), "净资产收益率": ("加权平均净资产收益率",),
    "毛利率": ("综合毛利率",),
    **{s+"活动现金流量净额": (s+"活动产生的现金流量净额",) for s in "经营 投资 筹资".split()},
}
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
AMOUNT = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
UNIT = re.compile(r"(?<!编制)(?:金额)?单位[：:]\s*(亿元|万元|千元|元)")
TITLE = re.compile(r"(合并|母公司)(?:资产负债表|利润表|现金流量表)")
PERIOD = re.compile(r"\|报告期\|指\|((?:\d{4}年度?、)+\d{4}年度?)\|")
RATIO_UNITS = {"流动比率": "倍", "净现比": "倍", "存货周转率": "次/年", "应收账款周转率": "次/年"}


def metric_name(label):
    label = re.sub(r"^\d+[.、](?=归属于)", "", label)
    label = re.sub(r"^(?:[一二三四五六七八九十]+、)?(?:(?:其中|减|加)[：:])?", "", label)
    label = re.sub(r"[（(](?:净亏损以.*填列|亿?元|万元|千元|[%％]|次/年|倍)[）)]$", "", label)
    return next((key for key, names in ALIASES.items() if label in names), label)


def lines(ref):
    return [re.sub(r"\s+", "", line) for span in ref.spans for line in span.text.splitlines()
            if line.strip()]


def period_for(req, ref, years):
    if req.period != "报告期":
        return req.period
    doc_years = YEAR.findall(ref.doc_title)
    if len(doc_years) == 1:
        return doc_years[0]
    return max(years, default="")


def period_index(items):
    """只采用同文档唯一、按时间递增的年度释义。"""
    definitions = {}
    for item in items:
        c = item.chunk
        if "报告期" not in c.text:
            continue
        for m in re.finditer(r"[^\n]+", c.text):
            match = PERIOD.fullmatch(re.sub(r"\s", "", m[0]))
            if match:
                years = tuple(YEAR.findall(match[1]))
                definitions.setdefault(c.doc_id, {})[years] = EvidenceSpan.take(
                    c, m.start(), m.end())
    return {doc: span for doc, choices in definitions.items() if len(choices) == 1
            for years, span in choices.items() if list(years) == sorted(set(years))}


def attach_period(ref, periods):
    span = periods.get(ref.doc_id)
    if (not span or span in ref.spans or "报告期各期" not in ref.text
            or "分别为" not in ref.text):
        return ref
    return replace(ref, spans=(*ref.spans, span), text=ref.text+"\n"+span.text,
                   token_count=ref.token_count+len(span.text)+1)


def series(req, ref, raw):
    definitions = {m[1] for line in raw if (m := PERIOD.fullmatch(line))}
    if len(definitions) != 1:
        return
    years = YEAR.findall(next(iter(definitions)))
    period = period_for(req, ref, years)
    if period not in years or years != sorted(set(years)):
        return
    names = "|".join(map(re.escape, (req.metric, *ALIASES.get(req.metric, ()))))
    pattern = rf"(?:^|[。；])报告期各期末?[，,](?:本?公司)?(?:{names})分别为([^，。；]+)"
    for span in ref.spans:
        for m in re.finditer(pattern, re.sub(r"\s", "", span.text)):
            values = re.split("[、及和]", m[1])
            if len(values) != len(years):
                continue
            matches = [re.fullmatch(f"({AMOUNT.pattern})(亿元|万元|千元|元|[%％])", x)
                       for x in values]
            if not all(matches) or len({x[2] for x in matches}) != 1:
                continue
            value, unit = matches[years.index(period)].groups()
            if req.metric.endswith("率") == (unit in "%％"):
                yield Operand(req.company, req.metric, period, value, unit.replace("％", "%"),
                              "", (ref.evidence_id,))


def cell_unit(metric, label, cell, units):
    if cell.endswith(("%", "％")) or re.search(r"[（(][%％][）)]", label):
        return "%" if metric.endswith("率") and metric not in RATIO_UNITS else ""
    if metric in RATIO_UNITS:
        return RATIO_UNITS[metric]
    if metric.endswith("率"):
        return ""
    local = re.search(r"[（(](亿元|万元|千元|元)[）)]", label)
    if local:
        return local[1]
    return next(iter(units)) if len(units) == 1 else ""


def amounts(req, ref):
    if req.metric in INVENTORY:
        if ref.source == "inventory":
            yield from inventory.amounts(req, ref)
        return
    raw = lines(ref)
    yield from series(req, ref, raw)
    units = set(UNIT.findall("\n".join(raw)))
    if len(units) > 1:
        return
    scope = ""
    header = []
    years = []
    for line in raw:
        title = TITLE.fullmatch(line)
        if title:
            scope, header, years = title[1], [], []
            continue
        if not line.startswith("|"):
            # Single dated factual sentence, no association across sentences.
            pattern = (r"(?:^|[。；])((?:19|20)\d{2})年(?:度)?" + re.escape(req.metric)
                       + r"(?:为|是|达到|[：:])(" + AMOUNT.pattern + r")(亿元|万元|千元|元|%)")
            for m in re.finditer(pattern, line):
                if period_for(req, ref, [m[1]]) == m[1]:
                    yield Operand(req.company, req.metric, m[1], m[2], m[3], "", (ref.evidence_id,))
            continue
        # Retain empty cells, including trailing placeholders.
        cells = line[1:-1].split("|")
        if not cells or all(not x or re.fullmatch(r":?-+:?", x) for x in cells):
            continue
        dates = [YEAR.match(x) for x in cells]
        if (any(dates) or "本期数" in cells) and (
            not cells[0] or cells[0] in ("项目", "科目", "主要财务指标", "主要会计数据")
        ):
            header = cells
            years = [d[0] for d in dates if d]
            if any(d and not re.fullmatch(
                r"\d{4}年(?:度|12月31日)?(?:/\d{4})?/?", x
            ) for x, d in zip(cells, dates, strict=True)):
                header, years = [], []
            continue
        if len(cells) < 2 or metric_name(cells[0]) != req.metric:
            continue
        if not years:
            # Relative columns must be anchored to an annual report title.
            y = YEAR.findall(ref.doc_title)
            if len(y) != 1 or "年度报告" not in ref.doc_title:
                continue
            if header and header[1:3] == ["本期数", "上年同期数"]:
                years = [y[0], str(int(y[0])-1)]
            elif len(cells) == 2 and req.metric == "研发投入":
                years = y
            else:
                continue
        period = period_for(req, ref, years)
        if not period or years.count(period) != 1:
            continue
        positions = [i for i, h in enumerate(header) if h.startswith(period)]
        if positions and len(cells) == len(header):
            col = positions[0]
        elif (len(cells) == len(header)-1 and header[1:2] == ["附注"]
              and ref.source == "statement" and positions):
            col = positions[0]-1
        elif not positions and len(cells) >= len(years)+1:
            col = 1+years.index(period)
        else:
            continue
        cell = cells[col]
        if len(years) >= 2 and not scope and header and not header[0]:
            # OCR blank separators can shift every value one column left.
            cols = [i for i, h in enumerate(header) if YEAR.match(h)]
            nonempty = [i for i, x in enumerate(cells) if i and x]
            if (len(nonempty) == len(cols) and cols[0] > 1
                    and all(i-j in (0, 1) for i, j in zip(cols, nonempty, strict=True))):
                cell = cells[nonempty[years.index(period)]]
        value = cell.rstrip("%％")
        unit = cell_unit(req.metric, cells[0], cell, units)
        if unit and AMOUNT.fullmatch(value):
            yield Operand(req.company, req.metric, period, value, unit, scope, (ref.evidence_id,))


def relevant_topic(metric, text, question):
    if "经营风险" in question and metric in ("风险因素", "应对措施"):
        if not re.search(r"经营风险|经营活动|生产安全|安全生产|原材料|宏观经济|行业周期|"
                         r"供应|客户集中|市场需求|产能|生产经营|安全风险|环保风险", text):
            return False
    if metric == "应对措施":
        return bool(re.search(r"(?:加强|建立|完善|实施|采取|推进|控制|优化|制定|开展|整改)"
                              r"[^。；]{2,60}", text))
    if metric == "风险因素":
        return "风险" in text
    return True


def narrative(req, ref, question):
    text = "".join(lines(ref))
    if ("经营风险" in question and req.metric in ("风险因素", "应对措施")
            and re.search("金融工具|退市风险|审计事项", ref.section)):
        return False
    if ("审计应对" in text or "审计程序" in text
            or not relevant_topic(req.metric, text, question)):
        return False
    if req.metric in ("风险因素", "应对措施") and re.search(
        r"(?:应对措施|风险的情况|风险因素)[：:]?[□☐]适用[√✓☑]不适用", text
    ):
        return False
    if req.period != "报告期" and req.period not in YEAR.findall(ref.doc_title+text):
        return False
    if req.metric == "应对措施" and not re.search(
        r"(?:公司|本集团|本期|本年|方面|针对|通过|为应对|持续|已经|采取|积极)"
        r"[^。；]{0,65}(?:完善|建立|整改|采取|推进|实施|优化|制定|强化|加强)", text
    ):
        return False
    if req.scope and not re.search(req.scope+r"(?:口径|报表|财务)", text):
        return False
    if req.metric in ("管理层讨论与分析", "主营业务") and re.search("原因|归因", question):
        target = "营业收入" if "营业收入" in question else "现金流" if "现金流" in question else ""
        return bool(re.search(target+r"[^。]{0,28}(?:主要是|主要系|由于|原因说明).{5,}", text))
    pattern = {
        "风险因素": r"[\u4e00-\u9fff]{2,}风险|风险因素.{6,}",
        "应对措施": (r"(?:风险|应对|防范|内控|安全生产).{0,150}"
                 r"(?:建立|完善|加强|实施|采取|推进|控制|制定|开展|优化)"),
        "主营业务": r"(?:主营业务|主要业务|主要从事).{6,}",
        "发展规划": r"(?:发展战略|发展规划|经营计划|公司将).{8,}",
        "管理层讨论与分析": r"主要是|主要系|经营情况|业务分析",
    }
    return bool(req.metric in pattern and re.search(pattern[req.metric], text))
