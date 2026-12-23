"""整行选择，绝不重写单元格。遇到多表、列数不一或语义不清时回退。"""

import re

from rag.compressor.base import EvidenceSpan
from rag.compressor.context import TableContext, UNIT_ANY, lines
from rag.compressor.text import BROAD, terms
from rag.schema import Chunk

_SEPARATOR = re.compile(r"\|\s*:?-{3,}:?\s*\|")
_PREFIX = re.compile(r"^(?:[一二三四五六七八九十]+、|[（(][一二三四五六七八九十\d]+[）)]|其中[:：]|[加减][:：])")
_GROUP = re.compile(r"^(?:[一二三四五六七八九十]+、|[（(][一二三四五六七八九十]+[）)])")
_AMOUNT = re.compile(r"[-(（]?\d[\d,.]*[)%）]?")
_YEAR = re.compile(r"20\d\d年")
_ALIASES = {"营收": "营业收入", "归母净利润": "归属于母公司股东的净利润"}


def _cells(text: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", text.strip()[1:-1])]


def _structural(cells: list[str]) -> bool:
    # 子表头（金额/比例等）、表内重新出现的年份及分组标题。
    populated = [c for c in cells if c]
    # 表内“单位：元/万元”等本地单位行是必须保留的结构证据，不参与数据行裁剪。
    if any(UNIT_ANY.search(c) for c in populated):
        return True
    if any(_YEAR.search(c) for c in populated) and not any(
        _AMOUNT.fullmatch(c) for c in populated
    ):
        return True
    if len(populated) == 1:
        return populated[0].endswith(("：", ":")) or populated[0] in ("项目", "类别")
    return not any(re.search(r"\d", c) for c in populated) and any(
        word in c for c in populated for word in ("占比", "金额", "项目", "比例", "数量", "单价")
    )


def _score(query: str, keys: set[str], cells: list[str]) -> float:
    labels = [re.sub(r"\s+", "", c) for c in cells if re.search(r"[\u4e00-\u9fffA-Za-z]", c)]
    best = 0.0
    for label in labels:
        label = _PREFIX.sub("", label)
        if len(label) < 2 or label in ("项目", "金额", "比例", "合计", "小计"):
            continue
        if label in query:
            best = max(best, 2.0)
        else:
            words = terms(label)
            overlap = len(words & keys)
            if overlap >= 2:
                best = max(best, overlap / len(words))
    return best


def extract_table(
    query: str, chunk: Chunk, context: TableContext, *, trim: bool = True
) -> list[EvidenceSpan]:
    local = lines(chunk)
    prior = list(context.earlier)
    rows = prior + local
    prefix = list(context.captions)
    if context.metadata_header:
        # 未找到表首时只展示原块和索引提供的表头，不猜测二级表头。
        return local
    pipes = [i for i, row in enumerate(rows) if row.text.strip().startswith("|")]
    if not pipes or len(pipes) < 2:
        return prefix + local
    head = pipes[0]
    if not _SEPARATOR.search(rows[pipes[1]].text):
        return prefix + local
    keep = set(range(head + 1)) | {pipes[1]}
    unit_rows = {
        i for i in pipes
        if any(UNIT_ANY.search(cell) for cell in _cells(rows[i].text) if cell)
    }
    keep.update(unit_rows)
    structural = set()
    data = []
    width = len(_cells(rows[head].text))
    safe = (pipes == list(range(head, pipes[-1] + 1))
            and all(rows[i].text.rstrip().endswith("|") for i in pipes))
    group = None
    groups = {}
    for i in pipes[2:]:
        cells = _cells(rows[i].text)
        if len(cells) != width or _SEPARATOR.search(rows[i].text):
            safe = False
        if _structural(cells):
            structural.add(i)
            group = None
            continue
        label = next((c for c in cells if c), "")
        if _GROUP.match(label):
            group = i
        if group is not None:
            groups[i] = group
        if i >= len(prior):
            data.append((i, cells))

    # 保留表题、表外说明和全部注释，包含可能决定统计口径的限定语。
    keep.update(i for i in range(len(prior), len(rows)) if i not in pipes)
    full = keep | structural | set(range(len(prior), len(rows)))
    full.update(groups[i] for i, _ in data if i in groups)
    selected = full
    if trim and safe and data and not BROAD.search(query):
        for alias, metric in _ALIASES.items():
            query = query.replace(alias, metric)
        if "毛利率" in query:
            query += " 营业收入 营业成本"
        keys = terms(query)
        scores = {i: _score(query, keys, cells) for i, cells in data}
        best = max(scores.values())
        if best >= 0.45:
            chosen = {i for i, score in scores.items() if score >= min(0.6, best * 0.85)}
            selected = keep | chosen | {groups[i] for i in chosen if i in groups}
            selected.update(i for i in structural if i < max(chosen))
    return prefix + [rows[i] for i in sorted(selected)]
