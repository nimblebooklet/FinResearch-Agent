"""PDF 解析器：PDF -> Document（纯文本）+ Block 流（带版面信息）。

设计要点（方案卡 #03 / #04）：
  1. 忠实还原，不做判断：PDF 里没有「标题」，只有「坐标 + 字号 + 文字」。
     本模块只把散落的文字片段聚成行，标题识别交给 chunker。
  2. 页眉页脚在这里剔除：条件是「位于页面上下边缘」且「跨页重复」。
     单靠位置会误删正文，单靠重复会误删「单位：元」这类合法重复。
  3. 表格由 pdfplumber 单独提取（tables.py），在拼接 Document.text 之前
     就把表内行替换成一条 markdown 块 —— 这样偏移量仍然自洽，
     chunk.text == doc.text[start:end] 这条 invariant 不会破。
  4. Block.start/end 指向 Document.text 的切片。
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from rag.parser.tables import TableRegion, extract_tables
from rag.schema import Block, Document

log = logging.getLogger(__name__)

_HEADER_ZONE = 0.88   # 归一化 y 高于此值 -> 页面顶部
_FOOTER_ZONE = 0.12   # 低于此值 -> 页面底部（PDF 原点在左下角）
_REPEAT_RATIO = 0.30  # 出现在 30% 以上页面的重复行才可能是页眉页脚
_MIN_REPEAT = 3

# 「8 / 143」「第 8 页」「22」这类纯页码行
_PAGE_NO_RE = re.compile(r"^(?:第)?[0-9一二三四五六七八九十百]{1,4}(?:页|/[0-9]{1,4})?$")
_DIGITS_RE = re.compile(r"[0-9]+")
_NON_DIGIT_RE = re.compile(r"\D+")

# 页码与页序的允许偏差：招股书常有封面/目录导致的页码偏移
_PAGE_NO_TOLERANCE = 10

# 行首/行尾不该被空格隔开的标点
_NO_SPACE_BEFORE = set("，。、；：？！）】》”’%,.;:?!)]}")


def _norm(text: str) -> str:
    """归一化后用于跨页重复统计：去掉数字与空白。"""
    return _DIGITS_RE.sub("", text).replace(" ", "").strip()


def _est_width(text: str, size: float) -> float:
    """粗估一段文字的显示宽度：中文按 1 em，其余按 0.52 em。"""
    width = 0.0
    for ch in text:
        width += size if ord(ch) > 0x2E7F else size * 0.52
    return width


def _join_parts(parts: list[tuple[float, float, bool, str]]) -> str:
    """把同一行的文字片段按 x 顺序拼起来，必要时补一个空格。

    PDF 里「第四节」和「公司治理」常是两次独立绘制，中间的空隙不是空格字符，
    只能靠坐标间隙推断。
    """
    out: list[str] = []
    prev_x = 0.0
    prev_w = 0.0
    for x, size, _bold, text in parts:
        if out:
            gap = x - (prev_x + prev_w)
            if gap > max(1.2, 0.4 * size) and text[:1] not in _NO_SPACE_BEFORE:
                out.append(" ")
        out.append(text)
        prev_x, prev_w = x, _est_width(text, size)
    return "".join(out).strip()


def _to_lines(runs: list[tuple[float, float, float, bool, str]]) -> list[tuple[float, float, float, bool, str]]:
    """把 (y, x, size, bold, text) 片段按 y 聚成行。

    Returns:
        [(y, x, size, bold, text)]，按阅读顺序（从上到下）排列。
    """
    if not runs:
        return []
    runs.sort(key=lambda r: (-r[0], r[1]))

    groups: list[list[tuple[float, float, bool, str]]] = []
    group_y: list[float] = []
    group_size: list[float] = []

    for y, x, size, bold, text in runs:
        if groups:
            tol = max(1.5, 0.35 * max(size, group_size[-1]))
            if abs(group_y[-1] - y) <= tol:
                groups[-1].append((x, size, bold, text))
                group_size[-1] = max(group_size[-1], size)
                continue
        groups.append([(x, size, bold, text)])
        group_y.append(y)
        group_size.append(size)

    lines: list[tuple[float, float, float, bool, str]] = []
    for y, parts in zip(group_y, groups):
        parts.sort(key=lambda p: p[0])
        lines.append((
            y,
            parts[0][0],
            max(p[1] for p in parts),
            any(p[2] for p in parts),
            _join_parts(parts),
        ))
    return lines


def _looks_like_page_no(text: str, page: int) -> bool:
    """判断一行是否是「本页的页码」，而不是表格里的一个数字。

    只靠形状不够：表格单元格里的 2004 长得和页码一样。所以再加一条
    「数值必须接近当前页序」，避免把财务数字当页码删掉。
    """
    compact = text.replace(" ", "")
    if not _PAGE_NO_RE.match(compact):
        return False
    if "/" in compact or "页" in compact:  # 形如 "8 / 143"、"第 8 页"，明确是页码
        return True
    digits = _NON_DIGIT_RE.sub("", compact)
    if not digits:  # 纯中文数字，少见，按页码处理
        return True
    return abs(int(digits) - page) <= _PAGE_NO_TOLERANCE


def _drop_running_heads(rows: list[tuple], total_pages: int) -> list[tuple]:
    """剔除页眉、页脚与页码。

    双重条件：位于上下边缘区域 + 跨页重复出现（或形如本页页码）。
    """
    counter: Counter[str] = Counter()
    for row in rows:
        rel = row[2]
        if rel >= _HEADER_ZONE or rel <= _FOOTER_ZONE:
            key = _norm(row[6])
            if key:
                counter[key] += 1

    threshold = max(_MIN_REPEAT, int(total_pages * _REPEAT_RATIO))
    repeated = {key for key, count in counter.items() if count >= threshold}

    kept: list[tuple] = []
    dropped_head = 0
    dropped_pageno = 0
    for row in rows:
        page, rel, text = row[0], row[2], row[6]
        if not (rel >= _HEADER_ZONE or rel <= _FOOTER_ZONE):
            kept.append(row)
            continue
        if _norm(text) in repeated:
            dropped_head += 1
            continue
        if _looks_like_page_no(text, page):
            dropped_pageno += 1
            continue
        kept.append(row)

    log.info("dropped %d running heads, %d page numbers", dropped_head, dropped_pageno)
    return kept


def _assemble(
    rows: list[tuple],
    heights: list[float],
    regions: list[TableRegion],
) -> list[tuple[str, object]]:
    """按阅读顺序把「文字行」与「表格」交错排好。

    落在表格 bbox 内的行会被丢弃 —— 它们的内容已经在 markdown 里了。
    """
    by_page: dict[int, list[tuple]] = {}
    for row in rows:
        by_page.setdefault(row[0], []).append(row)

    tables_by_page: dict[int, list[TableRegion]] = {}
    for region in regions:
        tables_by_page.setdefault(region.page, []).append(region)

    ordered: list[tuple[str, object]] = []
    for page in sorted(set(by_page) | set(tables_by_page)):
        height = heights[page - 1] if 0 < page <= len(heights) else 842.0
        page_tables = sorted(tables_by_page.get(page, []), key=lambda t: t.top)
        emitted: set[int] = set()

        for row in by_page.get(page, []):
            y_top = height - row[1]
            index = next(
                (i for i, table in enumerate(page_tables) if table.contains(y_top, row[3])),
                None,
            )
            if index is None:
                ordered.append(("text", row))
                continue
            if index not in emitted:
                emitted.add(index)
                ordered.append(("table", page_tables[index]))

        # 整页只有图、没有文字行的表格也要收进来
        for i, table in enumerate(page_tables):
            if i not in emitted:
                ordered.append(("table", table))

    return ordered


def _build_blocks(ordered: list[tuple[str, object]], heights: list[float]) -> tuple[list[Block], str]:
    """把交错序列落成 Block 列表与 Document.text，偏移量一次算清。"""
    blocks: list[Block] = []
    texts: list[str] = []
    pos = 0

    for kind, item in ordered:
        if kind == "text":
            page, y, _rel, x, size, bold, text = item  # type: ignore[misc]
            block = Block(page=page, text=text, size=size, y=y, x=x, bold=bold,
                          start=pos, end=pos + len(text), kind="text")
        else:
            table: TableRegion = item  # type: ignore[assignment]
            height = heights[table.page - 1] if 0 < table.page <= len(heights) else 842.0
            block = Block(page=table.page, text=table.markdown, size=0.0,
                          y=height - table.top, x=table.x0, bold=False,
                          start=pos, end=pos + len(table.markdown), kind="table",
                          height=max(0.0, table.bottom - table.top))

        texts.append(block.text)
        pos += len(block.text) + 1  # +1 = "\n" 分隔符
        blocks.append(block)

    return blocks, "\n".join(texts)


class PdfParser:
    """基于 pypdf + pdfplumber 的 PDF -> (Document, blocks) 解析器。

    只适用于带 ToUnicode 映射的 PDF；扫描件或缺失 ToUnicode 的中文字体
    （例如本项目的招商银行年报）会抽出乱码，此时需要 OCR 或换解析器。
    """

    def __init__(self, *, strip_running_heads: bool = True, use_tables: bool = True) -> None:
        self.strip_running_heads = strip_running_heads
        self.use_tables = use_tables

    def parse(self, path: str | Path) -> tuple[Document, list[Block]]:
        path = Path(path)
        data = path.read_bytes()
        reader = PdfReader(io.BytesIO(data))
        total_pages = len(reader.pages)

        # row = (page, y_abs, y_rel, x, size, bold, text)
        rows: list[tuple[int, float, float, float, float, bool, str]] = []
        heights: list[float] = []

        for pno, page in enumerate(reader.pages, start=1):
            try:
                height = float(page.mediabox.height) or 842.0
            except Exception:
                height = 842.0
            heights.append(height)

            runs: list[tuple[float, float, float, bool, str]] = []

            def visitor(text, cm, tm, font_dict, font_size, _runs=runs) -> None:  # noqa: ANN001
                chunk_text = text.replace("\n", " ").strip()
                if not chunk_text:
                    return
                try:
                    y = float(tm[5])
                    x = float(tm[4])
                    size = float(font_size)
                except (TypeError, ValueError, IndexError):
                    return
                bold = False
                try:
                    if font_dict:
                        bold = "bold" in str(font_dict.get("/BaseFont", "")).lower()
                except Exception:
                    bold = False
                _runs.append((y, x, size, bold, chunk_text))

            try:
                page.extract_text(visitor_text=visitor)
            except Exception as exc:  # 单页失败不影响整篇
                log.warning("page %d extract failed: %r", pno, exc)

            for y, x, size, bold, text in _to_lines(runs):
                rows.append((pno, y, y / height, x, size, bold, text))

            if pno % 100 == 0:
                log.info("parsed %d/%d pages", pno, total_pages)

        if self.strip_running_heads:
            rows = _drop_running_heads(rows, total_pages)

        regions = extract_tables(path) if self.use_tables else []
        ordered = _assemble(rows, heights, regions)
        blocks, full_text = _build_blocks(ordered, heights)

        doc = Document(
            doc_id=hashlib.sha1(data).hexdigest()[:10],
            source=path.name,
            text=full_text,
            title=self._title(reader) or path.stem,
            meta={
                "pages": total_pages,
                "blocks": len(blocks),
                "tables": len(regions),
            },
        )
        return doc, blocks

    @staticmethod
    def _title(reader: PdfReader) -> str:
        try:
            metadata = reader.metadata or {}
            return str(metadata.get("/Title") or "").strip()
        except Exception:
            return ""
