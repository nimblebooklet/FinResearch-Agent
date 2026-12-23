"""在已加载的索引上找连续的表格片段和紧邻说明，不读 PDF 或发网络请求。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag.compressor.base import EvidenceSpan
from rag.retriever.base import IndexedChunk
from rag.schema import Chunk

UNIT = re.compile(r"^(?:金额)?单位\s*[：:]|^币种\s*[：:]")
UNIT_ANY = re.compile(
    r"(?<!编制)(?:金额)?单位\s*[：:][^，。；;|)）]*|(?<!编制)币种\s*[：:][^，。；;|)）]*"
)
STATEMENT = re.compile(
    r"^(?:[（(][一二三四五六七八九十\d]+[）)]\s*)?"
    r"(?:合并|母公司|公司)?(?:资产负债表|利润表|现金流量表|所有者权益变动表)$"
)
_CAPTION = re.compile(
    r"^(?:编制单位[：:].+|20\d\d\s*年[\s\d年月日—–至.-]*|"
    r"[（(][一二三四五六七八九十\d]+[）)][^。！？；]{1,36})$"
)
_SEPARATOR_TOKENS = ("<separator>",)
_LABEL_TOKENS = frozenset({"项目", "类别", "科目", "指标", "名称", "项目名称"})


def _table_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped[1:-1])]


def _is_separator(line: str) -> bool:
    cells = _table_cells(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def _leading_tokens(line: str) -> tuple[str, ...]:
    cells = _table_cells(line) or []
    return tuple(re.sub(r"\s+", "", cell) for cell in cells if cell)


def _looks_structural(line: str) -> bool:
    cells = _table_cells(line)
    if not cells:
        return False
    populated = [re.sub(r"\s+", "", cell) for cell in cells if cell.strip()]
    if any(re.search(r"20\d\d年", cell) for cell in populated) and not any(
        re.fullmatch(r"[-(（]?\d[\d,.]*[)%）]?", cell) for cell in populated
    ):
        return True
    if len(populated) == 1:
        return populated[0].endswith(("：", ":")) or populated[0] in ("项目", "类别")
    return not any(re.search(r"\d", cell) for cell in populated) and any(
        word in cell for cell in populated
        for word in ("占比", "金额", "项目", "比例", "数量", "单价")
    )


def _header_layout(text: str) -> tuple[tuple[str, ...], ...] | None:
    """返回完整多层表头的逻辑列签名（主表头、分隔行、所有结构化子表头）。

    去掉纯空占位列后再比较；真实列名或列数不同仍不相等。后续会结合数据行
    非空列数校验，确保空白表头列没有被塞入数据。
    """
    rows = [line for line in text.splitlines() if line.strip()]
    if len(rows) < 2 or _table_cells(rows[0]) is None or not _is_separator(rows[1]):
        return None
    main = _leading_tokens(rows[0])
    if len(main) < 2:
        return None
    layout: list[tuple[str, ...]] = [main, _SEPARATOR_TOKENS]
    for line in rows[2:]:
        if _table_cells(line) is None or not _looks_structural(line):
            break
        layout.append(_leading_tokens(line))
    return tuple(layout)


def _headers_match(previous_text: str, current_text: str) -> bool:
    previous = _header_layout(previous_text)
    current = _header_layout(current_text)
    return previous is not None and current is not None and previous == current


def _header_matches_meta(text: str, header: str) -> bool:
    """检查表体首部与索引表头的主表头逻辑列一致。"""
    found = _header_layout(text)
    expected = _header_layout(header)
    return found is not None and expected is not None and found[0] == expected[0]


_NOTE_OR_TITLE = re.compile(r"^(?:注|说明|数据来源|资料来源|附注|单位|币种)[：:]")
_STATEMENT_SUFFIX = re.compile(
    r"(?:合并|母公司|公司)?(?:资产负债表|利润表|现金流量表|所有者权益变动表)$"
)
_NUMERIC_CELL = re.compile(r"[-(（]?[\d,]+(?:\.\d+)?[%)）]?|-")


def _is_group_heading(line: str) -> bool:
    cells = _table_cells(line)
    if not cells:
        return False
    populated = [cell.strip() for cell in cells if cell.strip()]
    if len(populated) != 1 or not populated[0].endswith(("：", ":")):
        return False
    heading = populated[0].rstrip("：:")
    return not (
        _STATEMENT_SUFFIX.search(heading) or re.search(r"20\d\d年", heading)
    )


def _looks_like_note_or_title(line: str) -> bool:
    cells = _table_cells(line)
    if not cells:
        return False
    populated = [cell.strip() for cell in cells if cell.strip()]
    if not populated:
        return False
    first = populated[0]
    if _NOTE_OR_TITLE.match(first):
        return True
    return len(populated) == 1 and bool(_STATEMENT_SUFFIX.search(first))


def _header_shape(
    block: Sequence[str], layout: tuple[tuple[str, ...], ...]
) -> tuple[int, int] | None:
    """返回原始列宽与数据行允许的最大非空单元格数。"""
    header_count = len(layout)
    widths = set()
    header_lines = block[:header_count]
    for line in header_lines:
        cells = _table_cells(line)
        if cells is None:
            return None
        widths.add(len(cells))
    if len(widths) != 1:
        return None
    width = widths.pop()
    if width < 2:
        return None
    token_rows = [row for row in layout if row != _SEPARATOR_TOKENS]
    largest = max(len(row) for row in token_rows)
    max_rows = [row for row in token_rows if len(row) == largest]
    has_label = any(token in _LABEL_TOKENS for row in max_rows for token in row)
    expected = largest if has_label else largest + 1
    return width, expected


def _unit_mentions(text: str) -> list[str]:
    """找本地单位/币种说明；表格行和普通文字中的都算。"""
    found: list[str] = []
    for line in text.splitlines():
        cells = _table_cells(line)
        candidates = cells if cells is not None else [line]
        for cell in candidates:
            value = cell.strip()
            if value and UNIT_ANY.search(value):
                found.append(value)
    return found


def _local_table_units(text: str) -> list[str]:
    """只扫当前表格的连续管道行；表后下一张表的题注/单位不属于当前表。"""
    found: list[str] = []
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("|"):
            if in_table:
                break
            continue
        in_table = True
        cells = _table_cells(stripped)
        if cells is None:
            cells = [cell.strip() for cell in stripped.split("|") if cell.strip()]
        for cell in cells:
            if cell and UNIT_ANY.search(cell):
                found.append(cell)
    return found


def _valid_data_row(
    line: str, shape: tuple[int, int], *, require_value: bool = False
) -> bool:
    cells = _table_cells(line)
    width, max_populated = shape
    if (not cells or len(cells) != width or _is_separator(line)
            or _looks_structural(line)):
        return False
    if _unit_mentions(line) or _looks_like_note_or_title(line):
        return False
    first_index = next((i for i, cell in enumerate(cells) if cell.strip()), None)
    if first_index is None:
        return False
    if sum(bool(cell.strip()) for cell in cells) > max_populated:
        return False
    if not require_value:
        return True
    # 末行/续片若要作为严格锚点，至少应有一个真实的数值或 "-" 占位。
    return any(
        _NUMERIC_CELL.fullmatch(cell.strip())
        for index, cell in enumerate(cells)
        if index != first_index and cell.strip()
    )


def _table_block(text: str) -> list[str]:
    """取文本开头连续的管道表格块；表后的正文/下一张表题注不属于本表。"""
    rows: list[str] = []
    started = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("|"):
            rows.append(stripped)
            started = True
        elif started:
            break
    return rows


def _table_text_clean(
    text: str, *, require_values: bool = False
) -> tuple[bool, tuple[int, int] | None]:
    """整块从表头开始的表格是否结构确定、无注释/单位/额外数据列。"""
    rows = _table_block(text)
    layout = _header_layout("\n".join(rows))
    if layout is None or not rows:
        return False, None
    shape = _header_shape(rows, layout)
    header_count = len(layout)
    if shape is None or len(rows) <= header_count:
        return False, None
    for row in rows[header_count:]:
        if not require_values and _is_group_heading(row):
            continue
        if not _valid_data_row(row, shape, require_value=require_values):
            return False, None
    return True, shape


def _continuation_text_clean(
    text: str, shape: tuple[int, int],
    header_layout: tuple[tuple[str, ...], ...], *, require_values: bool = False
) -> bool:
    """数据续片必须是同一结构的数据行，允许开头重复完整相同的多层表头。"""
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not rows:
        return False
    repeated = _header_layout(text)
    if repeated is not None:
        if repeated != header_layout:
            return False
        rows = rows[len(header_layout):]
    return all(
        (not require_values and _is_group_heading(row))
        or _valid_data_row(row, shape, require_value=require_values)
        for row in rows
    )


def _is_full_table_block(text: str) -> bool:
    """整段就是一张从表头开始、以数据行结束的干净表格（没有表前/表后正文）。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    block = _table_block(text)
    ok, shape = _table_text_clean(text, require_values=True)
    return bool(
        block and shape is not None and ok and len(block) == len(lines)
        and _valid_data_row(block[-1], shape, require_value=True)
    )


def _table_chain_clean(
    chunks: Sequence[Chunk], header: str, *, strict: bool = False
) -> bool:
    """表头首块 + 同表数据续片均结构确定，且无本地单位/注释/新表题干扰。"""
    if not chunks:
        return False
    ok, shape = _table_text_clean(chunks[0].text, require_values=strict)
    if (not ok or shape is None
            or (header and not _header_matches_meta(chunks[0].text, header))):
        return False
    layout = _header_layout("\n".join(_table_block(chunks[0].text)))
    if layout is None:
        return False
    return all(
        _continuation_text_clean(
            chunk.text, shape, layout, require_values=strict
        )
        for chunk in chunks[1:]
    )


def lines(chunk: Chunk) -> list[EvidenceSpan]:
    return [EvidenceSpan.take(chunk, m.start(), m.end())
            for m in re.finditer(r"[^\r\n]+", chunk.text) if m.group().strip()]


@dataclass(frozen=True)
class TableContext:
    captions: tuple[EvidenceSpan, ...] = ()
    earlier: tuple[EvidenceSpan, ...] = ()
    metadata_header: str = ""


class ContextIndex:
    def __init__(self, chunks: Sequence[IndexedChunk]) -> None:
        self.titles = {item.doc_id: item.doc_title for item in chunks}
        self.previous: dict[str, Chunk] = {}
        ordered = sorted((item.chunk for item in chunks), key=lambda c: (c.doc_id, c.start))
        for prev, cur in zip(ordered, ordered[1:]):
            if prev.doc_id == cur.doc_id and cur.start == prev.end + 1:
                self.previous[cur.chunk_id] = prev

    def _continued_table_predecessor(self, current: Chunk, header: str) -> Chunk | None:
        """识别“表尾仍为数据行、下一页重复同一表头”的断裂续表。

        有些跨页续表在解析时丢失了 ``table_part`` 元数据；只有同时满足同文档、
        相邻页、绝对字符连续、同章节、逻辑表头/子表头一致、页尾以表格数据行结束，
        且当前块确实从该表头开始时，才把前一页表格并入同一张表。上一块已有
        ``table_part`` 元数据时交给原有严格分段逻辑，不在此猜测。
        """
        prev = self.previous.get(current.chunk_id)
        if (not prev or prev.kind != "table" or current.kind != "table"
                or prev.section != current.section
                or current.page - prev.page != 1
                or prev.end + 1 != current.start
                or prev.meta.get("table_part") is not None
                or current.meta.get("table_part", 1) != 1
                or not header
                or not current.text.lstrip().startswith(header)
                or not _headers_match(prev.text, current.text)
                or not _is_full_table_block(prev.text)):
            return None
        return prev

    def table(self, chunk: Chunk, lookback: int) -> TableContext:
        # 按分段号、相同表头、连续偏移确认同一张长表。普通邻块的窗口从表首开始。
        first = chunk
        header = chunk.meta.get("table_header", "")
        parts = []
        while header and first.meta.get("table_part", 1) > 1:
            prev = self.previous.get(first.chunk_id)
            if (not prev or prev.kind != "table" or prev.section != chunk.section
                    or prev.meta.get("table_header") != header
                    or prev.meta.get("table_part") != first.meta["table_part"] - 1):
                return TableContext(metadata_header=header)
            parts.append(prev)
            first = prev
        earlier = tuple(s for c in reversed(parts) for s in lines(c))
        if parts and not _header_matches_meta(first.text, header):
            return TableContext(metadata_header=header)

        local = first.text.split("|", 1)[0].splitlines()
        chain_chunks = ([*reversed(parts)] if parts else []) + [chunk]
        local_units = [unit for item in chain_chunks for unit in _local_table_units(item.text)]
        # 本地说明优先，不沿用表外的其他报表口径或单位。
        if any(s.strip() for s in local) or local_units:
            return TableContext(earlier=earlier)

        captions: list[EvidenceSpan] = []
        # 对元数据重置的续表，只把上一页表格当作“单位回溯锚点”，不把它的表头/行
        # 再次拼进当前证据（当前页已重复表头；重复表头会破坏表格行数校验并阻止裁剪）。
        current = first
        lenient_clean = _table_chain_clean(chain_chunks, header)
        strict_clean = _table_chain_clean(chain_chunks, header, strict=True)
        cross_page_chain = len({item.page for item in chain_chunks}) > 1
        if parts and (not lenient_clean or (cross_page_chain and not strict_clean)):
            return TableContext(earlier=earlier)
        # 只有严格可确认的数据行链，才允许向上页表/题注找单位。
        if strict_clean:
            while True:
                prev_table = self._continued_table_predecessor(current, header)
                if prev_table is None:
                    break
                current = prev_table
        for _ in range(lookback):
            prev = self.previous.get(current.chunk_id)
            if not prev or current.page - prev.page not in (0, 1):
                break
            tail = lines(prev)
            if current.section != prev.section:
                # 表题有时落在上一块末尾。只有新节标题在该处明确出现才允许跨节补充。
                heading = current.section.split(" > ")[-1].strip()
                if not heading or not any(s.text.strip() == heading for s in tail[-5:]):
                    break
            for span in reversed(tail[-5:]):
                label = span.text.strip()
                if _CAPTION.match(label) and label.startswith(("(", "（")):
                    if captions:
                        captions.append(span)
                    break
                if len(label) > 80 or not (
                    UNIT.match(label) or STATEMENT.match(label) or _CAPTION.match(label)
                ):
                    break
                if label.startswith(("单位", "金额单位")) and any(
                    s.text.strip().startswith(("单位", "金额单位")) for s in captions
                ):
                    break
                captions.append(span)
                if STATEMENT.match(label):
                    break
            else:
                if len(tail) <= 5 and current.section == prev.section:
                    current = prev
                    continue
            break
        if not any(UNIT.match(s.text.strip()) or STATEMENT.match(s.text.strip()) for s in captions):
            captions.clear()
        return TableContext(tuple(reversed(captions)), earlier)
