"""表格提取：pdfplumber 找表格区域 → markdown。

为什么必须单独做：
  pypdf 按 y 坐标把文字聚成行，横向的列关系完全丢失。一张 5 列的表会被拆成
  「本期比 / 上年同 / 期增减」这种碎片，数字和列名对不上，问「2024 年营业收入」
  很可能答成 2023 年的数。pdfplumber 基于线条几何还原单元格，能拿到真正的行列矩阵。

坐标系统一：
  pdfplumber 的 y 从页面顶部往下，pypdf 从底部往上，换算 y_top = page_height - y_bottom。
  表格 bbox 用 (x0, top, x1, bottom)，top < bottom。

依赖：pdfplumber（MIT），底层是 pdfminer.six。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pdfplumber

log = logging.getLogger(__name__)

__all__ = ["TableRegion", "extract_tables", "to_markdown"]

# 判定「这一行属于某张表」时允许的坐标容差（pt），边框上的行容易差一点点
_BBOX_TOLERANCE = 2.0

# 合并单元格的中文竖排：每个字是独立绘制，拼出来是「成 都 开 发」
_CJK = "\u4e00-\u9fff"
_CJK_SPACE = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")


@dataclass(frozen=True, slots=True)
class TableRegion:
    """一张被识别出来的表格。"""

    page: int
    x0: float
    top: float
    x1: float
    bottom: float
    markdown: str

    def contains(self, y_top: float, x: float) -> bool:
        """判断一个点（已换算成「距页面顶部」的坐标）是否落在表格内。"""
        return (
            self.top - _BBOX_TOLERANCE <= y_top <= self.bottom + _BBOX_TOLERANCE
            and self.x0 - _BBOX_TOLERANCE <= x <= self.x1 + _BBOX_TOLERANCE
        )


def _clean_cell(cell: str | None) -> str:
    """单元格清洗：去掉内部换行与多余空白，折叠中文间空格，转义竖线。"""
    if not cell:
        return ""
    text = " ".join(str(cell).split())
    text = _CJK_SPACE.sub("", text)  # 「成 都 开 发」-> 「成都开发」
    return text.replace("|", "\\|")


def to_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    """二维单元格 -> markdown 表格；第一行当表头。

    会做两件规范化（都是针对合并单元格 / 竖排文字这些 PDF 排版残留）：
      1. 删除「整列都空」的列 —— 合并单元格展开后会产生大量空列，
         13 列里有 8 列全空，留着会把表格撑得没法读；
      2. 折叠中文之间的空格 —— 竖排文字被拆成单字时会有「成 都 开 发」。
    """
    cleaned = [[_clean_cell(cell) for cell in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if len(cleaned) < 2:
        return ""

    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]

    # 删除全空列
    keep = [j for j in range(width) if any(row[j] for row in cleaned)]
    if not keep:
        return ""
    if len(keep) != width:
        cleaned = [[row[j] for j in keep] for row in cleaned]
        width = len(keep)

    header, body = cleaned[0], cleaned[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def extract_tables(path: str | Path, *, progress_every: int = 100) -> list[TableRegion]:
    """逐页检测表格并转 markdown。

    单页失败不影响整篇：pdfplumber 在少数畸形页上会抛异常，跳过即可。
    """
    path = Path(path)
    regions: list[TableRegion] = []

    with pdfplumber.open(str(path)) as pdf:
        total = len(pdf.pages)
        for pno, page in enumerate(pdf.pages, start=1):
            try:
                found = page.find_tables()
            except Exception as exc:
                log.warning("page %d find_tables failed: %r", pno, exc)
                found = []

            for table in found:
                try:
                    data = table.extract()
                except Exception as exc:
                    log.warning("page %d table extract failed: %r", pno, exc)
                    continue
                markdown = to_markdown(data)
                if not markdown:
                    continue
                x0, top, x1, bottom = table.bbox
                regions.append(TableRegion(
                    page=pno, x0=float(x0), top=float(top),
                    x1=float(x1), bottom=float(bottom), markdown=markdown,
                ))

            if progress_every and pno % progress_every == 0:
                log.info("tables: scanned %d/%d pages, %d tables", pno, total, len(regions))

    log.info("tables: %d found in %s", len(regions), path.name)
    return regions
