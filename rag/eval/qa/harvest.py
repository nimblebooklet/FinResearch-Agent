"""候选挖掘：从索引里的表格块抽出可出题的事实。

只做程序能保证正确的事：
  行标签 = 指标，列头 = 年份，单元格 = 数值，表头附近 = 单位。
不调模型，不猜。挖出来的每个候选都必须满足「数值在全库唯一」，
否则 gold 会指向多个块，评测就没有意义。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from rag.retriever.base import IndexedChunk

__all__ = ["Candidate", "harvest", "parse_table", "company_of"]

_NUM_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_CELL_NUM_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_YEAR_RE = re.compile(r"(20\d{2})\s*年")
_UNIT_RE = re.compile(r"单位[：:]\s*([^\s，。；]{1,6})")
_METRIC_BAD = re.compile(r"^\d+$|^[%（）()]+$")

# 只保留财务指标：行标签必须命中这些词，否则大概率是客户名/地区名/产品名
_FIN_TERMS = (
    "营业收入", "营业总收入", "营业成本", "毛利", "净利润", "利润总额", "营业利润",
    "归属于母公司", "归母", "资产", "负债", "所有者权益", "股东权益", "现金流",
    "研发", "销售费用", "管理费用", "财务费用", "每股", "存货", "应收", "应付",
    "货币资金", "股本", "净资产", "所得税", "利息", "折旧", "摊销",
    "产能", "产量", "销量", "收入", "成本", "费用",
)

# 行标签里出现这些词，说明是一张「名单表」（前五大客户、子公司清单），不是指标表
_ENTITY_BAD = ("公司", "集团", "子公司", "有限", "股份", "科技", "产业", "客户", "供应商", "企业")

# 指标名前缀：「一、」「（二）」「1.」「其中：」「减：」
_PREFIX_RE = re.compile(
    r"^(?:[一二三四五六七八九十]+[、.]|[（(][一二三四五六七八九十\d]+[）)]|\d+[、.]|其中[：:]|加[：:]|减[：:])\s*"
)

# 文档标题 -> 公司简称。招股书的标题里没有公司名，只能手工映射。
_COMPANY_HINTS = (
    ("贵州茅台", "贵州茅台"),
    ("茅台", "贵州茅台"),
    ("中芯", "中芯国际"),
)


@dataclass(frozen=True, slots=True)
class Candidate:
    kind: str            # single | growth
    doc_title: str
    company: str
    metric: str
    unit: str
    page: int
    section: str
    chunk_id: str
    year: str = ""
    value: str = ""
    year_old: str = ""
    value_old: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def needle(self) -> str:
        return self.value


def company_of(doc_title: str) -> str:
    for hint, name in _COMPANY_HINTS:
        if hint in doc_title:
            return name
    return doc_title[:8]


def parse_table(text: str) -> tuple[list[str], list[list[str]]] | None:
    """解析 markdown 表格。返回 (表头, 数据行)；不是规范表格则 None。"""
    lines = [line for line in text.splitlines() if line.strip().startswith("|")]
    if len(lines) < 3:
        return None
    if "---" not in lines[1]:
        return None  # 续表块没有分隔线，表头在 meta 里，这里跳过

    def cells(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    header = cells(lines[0])
    body = [cells(line) for line in lines[2:]]
    return header, body


def _year_columns(header: Sequence[str]) -> dict[int, str]:
    """列下标 -> 年份。只认「2024年」「2023年末」这种写法。"""
    out: dict[int, str] = {}
    for index, cell in enumerate(header):
        match = _YEAR_RE.search(cell)
        if match and "增减" not in cell and "比例" not in cell:
            out[index] = match.group(1)
    return out


def _is_financial_metric(metric: str) -> bool:
    """行标签得像财务指标，而不是「某某有限公司」。"""
    if any(bad in metric for bad in _ENTITY_BAD):
        return False
    return any(term in metric for term in _FIN_TERMS)


def _unit_from(chunk_text: str, header: Sequence[str]) -> str:
    """单位可能在表外的「单位：元」行，也可能写在列头「金额（万元）」里。"""
    match = _UNIT_RE.search(chunk_text)
    if match:
        return match.group(1)
    for cell in header:
        if any(skip in cell for skip in ("增减", "比例", "变动")):
            continue
        found = re.search(r"[（(]([^）)]{1,6})[）)]", cell)
        if found and any(key in found.group(1) for key in ("元", "吨", "股")):
            return found.group(1)
    return ""


def clean_metric(metric: str) -> str:
    """去掉「一、」「其中：」这类前缀，留下真正的指标名。"""
    return _PREFIX_RE.sub("", metric).strip()


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def harvest(
    chunks: Sequence[IndexedChunk],
    *,
    per_doc_single: int = 10,
    per_doc_growth: int = 6,
) -> list[Candidate]:
    """挖候选。数值必须在全库唯一出现，否则丢弃。"""
    # 全库数值频次：用来保证 needle 唯一
    counts: Counter[str] = Counter()
    for item in chunks:
        for value in _NUM_RE.findall(item.chunk.text):
            counts[value] += 1

    singles: dict[str, list[Candidate]] = {}
    growths: dict[str, list[Candidate]] = {}

    for item in chunks:
        chunk = item.chunk
        if chunk.kind != "table" or int(chunk.meta.get("table_part", 1)) > 1:
            continue
        parsed = parse_table(chunk.text)
        if not parsed:
            continue
        header, body = parsed

        years = _year_columns(header)
        if not years:
            continue
        unit = _unit_from(chunk.text, header)
        company = company_of(item.doc_title)

        for row in body:
            if len(row) < 2:
                continue
            metric = clean_metric(row[0].strip())
            if not metric or len(metric) > 20 or _METRIC_BAD.search(metric):
                continue
            if not _is_financial_metric(metric):
                continue

            values: dict[str, str] = {}
            for column, year in years.items():
                if column >= len(row):
                    continue
                cell = row[column]
                if not _CELL_NUM_RE.match(cell):
                    continue
                if counts[cell] != 1 or len(cell) < 8:
                    continue
                values[year] = cell

            for year, value in values.items():
                singles.setdefault(item.doc_title, []).append(Candidate(
                    kind="single", doc_title=item.doc_title, company=company,
                    metric=metric, unit=unit, page=chunk.page, section=chunk.section,
                    chunk_id=chunk.chunk_id, year=year, value=value,
                ))

            if len(values) >= 2:
                ordered = sorted(values.items(), reverse=True)
                (year_new, value_new), (year_old, value_old) = ordered[0], ordered[1]
                new_f, old_f = _to_float(value_new), _to_float(value_old)
                if not new_f or not old_f:
                    continue
                rate = (new_f - old_f) / abs(old_f) * 100
                if abs(rate) > 500:
                    continue
                growths.setdefault(item.doc_title, []).append(Candidate(
                    kind="growth", doc_title=item.doc_title, company=company,
                    metric=metric, unit=unit, page=chunk.page, section=chunk.section,
                    chunk_id=chunk.chunk_id, year=year_new, value=value_new,
                    year_old=year_old, value_old=value_old,
                ))

    picked: list[Candidate] = []
    for group in (singles, growths):
        limit = per_doc_single if group is singles else per_doc_growth
        for doc_title in sorted(group):
            seen: set[tuple[str, str]] = set()
            count = 0
            for cand in group[doc_title]:
                key = (cand.metric, cand.year)
                if key in seen:
                    continue
                seen.add(key)
                picked.append(cand)
                count += 1
                if count >= limit:
                    break
    return picked


def growth_answer(cand: Candidate) -> str:
    """增长率由程序算，不让模型算数。"""
    new_f = _to_float(cand.value) or 0.0
    old_f = _to_float(cand.value_old) or 0.0
    if not old_f:
        return ""
    return f"{(new_f - old_f) / abs(old_f) * 100:.2f}%"
