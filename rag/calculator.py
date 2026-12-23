"""只对能从引用中复核、关系明确的两个财务操作数做十进制计算。"""

import re
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, localcontext

from rag.compressor import CompressedEvidence
from rag.generator import GeneratedAnswer, Operand, Status
from rag.router import Operation, operation

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_MAGNITUDE = re.compile(r"(?<![万千亿美欧港日])(?:亿元|万元|千元|元)(?![/／])")


@dataclass(frozen=True)
class Calculation:
    operation: Operation | str
    value: str
    unit: str
    formula: str
    evidence_ids: tuple[str, ...]
    scope: str = ""


class CannotCalculate(ValueError):
    """输入不足以唯一确定计算结果。"""


RATIOS = {
    "毛利率": ("营业收入", "营业成本"),
    "净利率": ("净利润", "营业收入"),
    "资产负债率": ("总负债", "总资产"),
    "流动比率": ("流动资产", "流动负债"),
    "净现比": ("经营活动现金流量净额", "净利润"),
}


def research_ratio(metric: str, answer: GeneratedAnswer) -> Calculation:
    """仅由研究执行器传入已按原表行、列定位的金额。"""
    if metric not in RATIOS or tuple(o.metric for o in answer.operands) != RATIOS[metric]:
        raise CannotCalculate("操作数与指标定义不符")
    a, b = answer.operands
    if (answer.status != Status.ANSWERED or not a.company or a.company != b.company
            or a.scope not in ("合并", "母公司") or a.scope != b.scope
            or a.unit != b.unit or not _MAGNITUDE.fullmatch(a.unit)
            or _period(a) != _period(b) or len({e.doc_id for e in answer.citations}) != 1):
        raise CannotCalculate("要求同公司、同报表口径、同期间和同单位")
    ids = tuple(dict.fromkeys(a.evidence_ids + b.evidence_ids))
    for op in (a, b):
        if set(op.evidence_ids) != _verify(op, answer):
            raise CannotCalculate("操作数未绑定原文")
    x, y = _number(a.value), _number(b.value)
    with localcontext() as ctx:
        ctx.prec = max(50, len(a.value) + len(b.value) + 8)
        if metric == "毛利率":
            numerator, divisor, expr = x-y, x, f"({x} − {y}) ÷ {x}"
        else:
            numerator, divisor, expr = x, y, f"{x} ÷ {y}"
        if divisor <= 0:
            raise CannotCalculate("分母非正，保留缺口")
        percent = metric in ("毛利率", "净利率", "资产负债率")
        value = (numerator * (100 if percent else 1) / divisor).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP)
    return Calculation(metric, str(value), "%" if percent else "倍",
                       expr + (" × 100%" if percent else ""), ids, a.scope)


def _clean(text: str) -> str:
    return re.sub(r"\s+", "", text).translate(str.maketrans("（），−％", "(),-%"))


def _number(text: str) -> Decimal:
    value = _clean(text)
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1]
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", value):
        raise CannotCalculate("只支持原始十进制金额或数量，不能用百分比代替。")
    return Decimal(value.replace(",", ""))


def _verify(op: Operand, answer: GeneratedAnswer) -> set[str]:
    """值须出现在所引原文中。返回包含原值的证据编号。"""
    _number(op.value)
    digits = _clean(op.value).replace(",", "")
    number = re.compile(r"(?<![\d.+(\-])" + re.escape(digits) + r"(?![\d.%])")
    magnitude = _MAGNITUDE.search(op.unit)
    supported = set()
    for evidence in answer.citations:
        if evidence.evidence_id not in op.evidence_ids:
            continue
        text = "".join(s.text for s in evidence.spans)
        if magnitude and magnitude.group() not in _MAGNITUDE.findall(text):
            continue
        if any(number.search(_clean(s.text).replace(",", "")) for s in evidence.spans):
            supported.add(evidence.evidence_id)
    if not supported:
        raise CannotCalculate("无法在引用原文中核对操作数或金额单位。")
    return supported


def _period(op: Operand) -> tuple[int, str]:
    text = _clean(op.period).replace("年度", "年")
    years = _YEAR.findall(text)
    if len(years) != 1:
        raise CannotCalculate("请提供两个明确的财务期间。")
    return int(years[0]), _YEAR.sub("", text).lstrip("年")


def _ratio_order(query: str, a: Operand, b: Operand) -> tuple[Operand, Operand]:
    left, _, right = _clean(query).partition("占")
    x, y = _clean(a.metric), _clean(b.metric)
    if not x or not y or x == y:
        raise CannotCalculate("请明确占比的分子与分母指标。")
    if "中" in left:
        total, _, part = left.rpartition("中")
        if x in part and y in total and not (y in part and x in total):
            return a, b
        if y in part and x in total and not (x in part and y in total):
            return b, a
    if x in left and y in right and not (y in left and x in right):
        return a, b
    if y in left and x in right and not (x in left and y in right):
        return b, a
    raise CannotCalculate("请使用“A占B的比例”明确计算方向。")


def calculate(query: str, answer: GeneratedAnswer) -> Calculation:
    kind = operation(query)
    if kind is None or answer.status != Status.ANSWERED or len(answer.operands) != 2:
        raise CannotCalculate("需要明确的计算方式和两个可核对的操作数。")
    return _calculate_pair(query, kind, answer, *answer.operands)


def _calculate_pair(
    query: str, kind: Operation, answer: GeneratedAnswer, a: Operand, b: Operand,
) -> Calculation:
    if not a.company or a.company != b.company or a.scope != b.scope:
        raise CannotCalculate("公司或报表口径不一致，请明确计算范围。")
    if any(scope in query and scope not in a.scope for scope in ("合并", "母公司")):
        raise CannotCalculate("提取的报表口径与问题不一致。")
    if not a.unit or a.unit != b.unit:
        raise CannotCalculate("缺少单位或两项单位不一致，不自动换算。")
    common = _verify(a, answer) & _verify(b, answer)
    if not a.scope and not common:
        raise CannotCalculate("两项来自不同证据且口径不明，请确认口径。")
    pa, pb = _period(a), _period(b)
    years = {int(x) for x in _YEAR.findall(query)}
    if not years.issubset({pa[0], pb[0]}):
        raise CannotCalculate("提取的期间与问题不一致。")
    if kind == Operation.SHARE:
        if pa != pb:
            raise CannotCalculate("占比要求同一期间。")
        a, b = _ratio_order(query, a, b)
    elif a.metric != b.metric or pa == pb or pa[1] != pb[1]:
        raise CannotCalculate("比较要求同一指标、两个可比期间。")
    else:
        if "环比" in query or ("同比" in query and abs(pa[0] - pb[0]) != 1):
            raise CannotCalculate("当前仅支持可比年度，不能确认相邻基期。")
        if len(years) == 1 and max(pa[0], pb[0]) not in years:
            raise CannotCalculate("提取的本期与问题不一致。")
        if pa < pb:
            a, b = b, a
        if "减去" in query or (kind == Operation.DIFFERENCE and "差值" in query):
            requested = _YEAR.findall(query)
            if len(requested) != 2:
                raise CannotCalculate("请明确两个期间的相减顺序。")
            if int(requested[0]) != _period(a)[0]:
                a, b = b, a
    x, y = _number(a.value), _number(b.value)
    with localcontext() as ctx:
        ctx.prec = max(50, len(a.value) + len(b.value) + 8)
        delta = x - y
        unit = a.unit
        if kind in (Operation.GROWTH, Operation.SHARE):
            if y <= 0:
                raise CannotCalculate("基期或分母为零或负数，无法可靠解释百分比。")
            numerator = x if kind == Operation.SHARE else delta
            value = (numerator * 100 / y).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            expr = f"{x}" if kind == Operation.SHARE else f"({x} − {y})"
            formula = f"{expr} ÷ {y} × 100%"
            unit = "%"
        else:
            absolute = kind == Operation.DIFFERENCE and "减去" not in query and "差值" not in query
            value = abs(delta) if absolute else delta
            formula = f"|{x} − {y}|" if absolute else f"{x} − {y}"
    ids = tuple(dict.fromkeys(a.evidence_ids + b.evidence_ids))
    return Calculation(kind, format(value, "f"), unit, formula, ids)


def _aligned_row(source: CompressedEvidence, pair: tuple[Operand, ...]) -> bool:
    """额外的并列试算只接受年份列清楚、两个金额可定位到同行的正式报表。"""
    rows = [
        _clean(s.text).strip()[1:-1].split("|") for s in source.spans
        if s.text.strip().startswith("|") and s.text.strip().endswith("|")
    ]
    if not rows:
        return False
    header = rows[0]
    columns = []
    for op in pair:
        year = str(_period(op)[0])
        matches = [i for i, cell in enumerate(header) if _YEAR.findall(cell) == [year]]
        if len(matches) != 1:
            return False
        columns.append(matches[0])
    metric = _clean(pair[0].metric)
    matching = [row for row in rows[1:] if re.sub(
        r"^(?:[一二三四五六七八九十]+、)?(?:其中|减|加)?[：:]?", "", row[0]
    ) == metric]
    if len(matching) != 1 or len(matching[0]) != len(header):
        return False
    return all(_number(matching[0][col]) == _number(op.value)
               for col, op in zip(columns, pair, strict=True))


def scoped_growth(query: str, answer: GeneratedAnswer) -> tuple[Calculation, ...]:
    """只在两个正式报表都能独立核实时并列试算，保留原始歧义。"""
    if (answer.status != Status.AMBIGUOUS or operation(query) != Operation.GROWTH
            or len(answer.operands) != 4 or "合并" in query or "母公司" in query):
        return ()
    ops = answer.operands
    if len({(o.company, o.metric, o.unit) for o in ops}) != 1:
        return ()
    outputs = []
    periods = None
    try:
        for scope in ("合并", "母公司"):
            pair = tuple(o for o in ops if o.scope == scope)
            if len(pair) != 2:
                return ()
            window = sorted(_period(o) for o in pair)
            if periods is not None and periods != window:
                return ()
            periods = window
            # 只引用该口径下同时承载两个值的报表，避免将旁证或另一口径混入公式。
            common = _verify(pair[0], answer) & _verify(pair[1], answer)
            source = next((
                e for e in answer.citations if e.evidence_id in common
                and any(re.search(scope + r"(?:资产负债表|利润表|现金流量表)$", _clean(s.text))
                        for s in e.spans)
                and _aligned_row(e, pair)
            ), None)
            if source is None:
                return ()
            bound = tuple(replace(o, evidence_ids=(source.evidence_id,)) for o in pair)
            result = _calculate_pair(query, Operation.GROWTH, answer, *bound)
            outputs.append(replace(result, scope=scope))
    except CannotCalculate:
        return ()
    return tuple(outputs)
