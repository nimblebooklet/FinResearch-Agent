"""存货分类表的账面余额、减值准备、净值必须由同一合计行支持。"""
import re
from decimal import Decimal

from agent.planner.priorities import INVENTORY
from rag.compressor import CompressedEvidence, EvidenceSpan
from rag.generator import Operand

TITLE = re.compile(r"(?:[（(]?[一二三四五六七八九十0-9]+[)）、.]\.?)?存货(?:分类)?$")
UNIT = re.compile(r"(?:金额)?单位[：:](万元|元)(?:币种[：:]人民币)?$")
VALUE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
GROUP = ["期间", "项目", "账面余额", "跌价准备", "账面净值", "占合计净额比例"]


def compact(text):
    return re.sub(r"\s+", "", text)


def cells(line):
    return [s for s in line.strip("|").split("|") if s]


def rows(spans, title):
    """仅接受可确定期间及列序的两种披露布局。"""
    lines = [compact(s.text) for s in spans]
    if len(lines) < 4 or not TITLE.fullmatch(lines[0]):
        return
    unit = UNIT.fullmatch(lines[1])
    if not unit or not all(s.startswith("|") and s.endswith("|") for s in lines[2:]):
        return
    head = cells(lines[2])
    body = [cells(s) for s in lines[3:] if not re.fullmatch(r"[|:-]+", s)]
    if head == GROUP:
        year = None
        for row in body:
            if not row:
                return
            if re.fullmatch(r"\d{4}年12月31日", row[0]):
                year = row.pop(0)[:4]
            if len(row) != 5 or not row[-1].endswith("%"):
                return
            if year and row[0] == "合计" and re.fullmatch(r"100(?:\.0+)?%", row[-1]):
                yield year, unit[1], row[1:4]
                year = None
    elif head == ["项目", "期末余额", "期初余额"] and body:
        years = re.findall(r"(?:19|20)\d{2}", title)
        if len(years) != 1 or "年度报告" not in title:
            return
        sub = body[0]
        if (len(sub) != 6 or sub[:3] != sub[3:] or sub[0] != "账面余额"
                or not sub[1].startswith("存货跌价准备") or sub[2] not in ("账面净值", "账面价值")):
            return
        for row in body[1:]:
            if not row or row[0] in ("项目", "期间") or "单位" in row[0]:
                return
            if row[0] == "合计" and len(row) == 7:
                yield years[0], unit[1], row[1:4]
                yield str(int(years[0])-1), unit[1], row[4:]
                return


def cross_check(ref, values):
    """返回精确差额。差额非零时只允许三列均可独立复加的披露，不以算式替换原值。"""
    def numbers(strings):
        if len(strings) == 3 and all(VALUE.fullmatch(v) for v in strings):
            return tuple(Decimal(v.replace(",", "")) for v in strings)

    totals = numbers(values)
    if not totals:
        return None
    gross, provision, net = totals
    delta = net-(gross-provision)
    if not delta:
        return delta
    precision = max(Decimal(1).scaleb(v.as_tuple().exponent) for v in totals)
    if abs(delta) > precision or cells(compact(ref.spans[2].text)) != GROUP:
        return None
    details = []
    for span in ref.spans[3:-1]:
        line = compact(span.text)
        if re.fullmatch(r"[|:-]+", line):
            continue
        row = cells(line)
        part = numbers(row[-4:-1])
        if not part or abs(part[0]-part[1]-part[2]) > precision:
            return None
        details.append(part)
    if len(details) >= 2 and tuple(map(sum, zip(*details, strict=True))) == totals:
        return delta


def warning(ref):
    for year, unit, values in rows(ref.spans, ref.doc_title):
        delta = cross_check(ref, values)
        if delta:
            return (f"{year}年三列分项之和均与各自合计一致，但账面净值与余额减跌价准备"
                    f"的结果相差{abs(delta)}{unit}。保留原表披露值，差额原因未核实。")
    return ""


def amounts(req, ref):
    if req.scope:
        return
    for year, unit, values in rows(ref.spans, ref.doc_title):
        if year != req.period or not all(VALUE.fullmatch(v) for v in values):
            continue
        if cross_check(ref, values) is not None:
            yield Operand(req.company, req.metric, year, values[INVENTORY.index(req.metric)],
                          unit, "", (ref.evidence_id,))


def inventory_index(items):
    """仅沿同一章节连续的行读取，遇到表外文本或新表头即结束。"""
    active = []
    last = heading = None
    for item in sorted(items, key=lambda i: (i.doc_id, i.chunk.start)):
        c = item.chunk
        if last and (last.doc_id != c.doc_id or last.section != c.section
                     or last.end+1 != c.start or c.page-last.page not in (0, 1)):
            active, heading = [], None
        last = c
        for m in re.finditer(r"[^\n]+", c.text):
            line = compact(m[0])
            span = EvidenceSpan.take(c, m.start(), m.end())
            if TITLE.fullmatch(line):
                heading, active = span, []
                continue
            if heading and line.startswith("√适用"):
                continue
            if heading and UNIT.fullmatch(line):
                active, heading = [heading, span], None
                continue
            heading = None
            if not active:
                continue
            if not line.startswith("|") or not line.endswith("|") or "单位" in line:
                active = []
                continue
            parts = cells(line)
            if len(active) == 2 and parts not in (GROUP, ["项目", "期末余额", "期初余额"]):
                active = []
                continue
            if len(active) > 2 and ("项目" in parts or "期间" in parts):
                active = []
                continue
            active.append(span)
            if "合计" not in parts:
                continue
            text = "[E1] "+"\n".join(s.text for s in active)
            if list(rows(active, item.doc_title)):
                yield CompressedEvidence("E1", c.chunk_id, c.doc_id, item.doc_title, c.page,
                                         c.section, "table", text, tuple(active), 1, 1.,
                                         "inventory", len(text))
            active = active[:3] if cells(compact(active[2].text)) == GROUP else []
