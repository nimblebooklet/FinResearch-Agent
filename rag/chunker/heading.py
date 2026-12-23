"""S1 结构切分的第一步：从版面还原章节树。

四步（M2.4a）：
  1. detect_body_size：按字符数加权找正文主字号（表格短行极多，按行投票会被带偏）
  2. _gap_ratios：算每行「上方留白 / 页内中位行距」
  3. heading_level：四条同时满足才判为标题 ——
       编号匹配（决定层级）
       + 长度 ≤ 60
       + 不以「。」「；」结尾（排除句子与列表项）
       + 字号大于正文 | 页首且层级 ≤2 | 行距比 ≥ 1.4
  4. build_tree：用栈还原层级，标题层级只回退不跳跃

为什么用行距而不是字号（实测结论，方案卡 #03 修订 D4）：
  茅台 2~5 级标题与正文同为 10.56pt 且不加粗，字号只能认出 1 级标题；
  而标题上方留白是页内中位行距的 1.7~2.9 倍，编号段落只有 0.8~1.0 倍，
  中间有 0.7 倍的空档，阈值取 1.4 两边都安全。
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterator, Sequence

from rag.chunker import patterns
from rag.chunker.base import SplitConfig
from rag.chunker.merge import merge_small
from rag.schema import Block, Chunk, Document, make_chunk_id

__all__ = [
    "Section",
    "detect_body_size",
    "heading_level",
    "build_tree",
    "iter_sections",
    "HeadingChunker",
]

# 目录行的省略号引导符：「第一节 释义........4」
# 用 4 个以上的点或 3 个以上的「…」，避免误伤正文里的中文省略号「……」
_DOT_LEADER_RE = re.compile(r"[.．]{4,}|…{3,}")

# 第一个 1 级标题之前的内容统一挂在这个虚拟章节下
PREAMBLE_SECTION = "前言"

# 句末标点：块尽量在这些字符之后断开，保证每块以完整句子收尾。
# 「；」不算严格句子结束，但它是分句边界，纳入它可以避免块被撑到 max_size。
_SENTENCE_ENDS = ("。", "！", "？", "；")


@dataclass(slots=True)
class Section:
    """章节树的一个节点。

    blocks 只装「本节自己的正文」，不含子节内容——切片时再决定是否拼接子节，
    这样树的结构不会被破坏。
    """

    title: str
    level: int
    page: int = 0
    blocks: list[Block] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)
    heading: Block | None = None


def detect_body_size(blocks: Sequence[Block]) -> float:
    """返回正文字号：按字符总数加权后出现最多的字号。

    表格块的字号记 0（它是一整张 markdown），必须排除，否则表格多的文档
    会把「正文主字号」算成 0。
    """
    counter: Counter[float] = Counter()
    for block in blocks:
        if block.kind != "text":
            continue
        counter[block.size] += len(block.text)
    if not counter:
        return 0.0
    return counter.most_common(1)[0][0]


def _gap_ratios(blocks: Sequence[Block]) -> dict[int, float | None]:
    """每行「与上一块底边的垂直间距 / 本页中位行距」，键为 block.start。

    关键是用「上一块的底边」而不是「上一块的 y」：表格块高度可能有几百 pt，
    用它顶边算间距会把表格后面的标题判成「间距异常小」，直接漏掉。
    中位行距只用「相邻两个文字行」的间距算，避免表格把基准拉偏。
    值为 None 表示页面首块。
    """
    by_page: dict[int, list[Block]] = {}
    for block in blocks:
        by_page.setdefault(block.page, []).append(block)

    ratios: dict[int, float | None] = {}
    for items in by_page.values():
        ordered = sorted(items, key=lambda b: -b.y)

        # 中位行距：只统计「上一块也是文字行」的间距
        deltas: list[float] = []
        for prev, cur in zip(ordered, ordered[1:]):
            if prev.kind == "text" and cur.kind == "text":
                deltas.append(prev.y - cur.y)
        median = statistics.median(deltas) if deltas else 0.0

        for prev, cur in zip(ordered, ordered[1:]):
            bottom = prev.y - prev.height
            ratios[cur.start] = (bottom - cur.y) / median if median > 0 else None
        if ordered:
            ratios[ordered[0].start] = None

    return ratios


def heading_level(
    block: Block,
    body_size: float,
    config: SplitConfig | None = None,
    *,
    gap_ratio: float | None = None,
    at_page_top: bool = False,
) -> int | None:
    """判断一个 block 是不是标题行；是则返回层级，否则 None。"""
    config = config or SplitConfig()

    if block.kind != "text":  # 表格块不是标题
        return None

    text = patterns.normalize(block.text)
    if not text or len(text) > config.heading_max_len:
        return None

    if _DOT_LEADER_RE.search(text):  # 目录行，不是正文标题
        return None

    level = patterns.level_of(text)
    if level is None:
        return None

    if text.endswith(("。", "；")):
        return None

    if body_size > 0 and block.size >= body_size * config.title_ratio:
        return level

    if at_page_top and level <= 2:
        return level

    if gap_ratio is not None and gap_ratio >= config.heading_gap_ratio:
        return level

    return None


def _preamble_keeps_sections(levels: Sequence[int | None], texts: Sequence[str], end: int) -> bool:
    """前言区（第一个 1 级标题之前）是否值得保留章节结构。

    条件：2 级标题至少 3 个，且编号从 1 开始连续。
      中芯「重大事项提示」一~十四连续 —— 保留，14 个子节各有内容；
      茅台「重要提示」一、四、五、七跳号 —— 不保留，整体当一段前言，
      否则会切出 4 个只有两三行的假章节。
    """
    numbers: list[int] = []
    for i in range(end):
        if levels[i] == 2:
            value = patterns.number_of(texts[i])
            if value is not None:
                numbers.append(value)
    return len(numbers) >= 3 and numbers == list(range(1, len(numbers) + 1))


def build_tree(
    blocks: Sequence[Block],
    body_size: float | None = None,
    *,
    config: SplitConfig | None = None,
) -> Section:
    """把扁平的 block 流还原成章节树。

    返回 level=0 的虚拟根，真正的章节都是它的子孙；
    第一个 1 级标题之前的正文（封面、重要提示、目录）挂在根节点上。
    """
    config = config or SplitConfig()
    if body_size is None:
        body_size = detect_body_size(blocks)

    gaps = _gap_ratios(blocks)
    levels = [
        heading_level(
            block,
            body_size,
            config,
            gap_ratio=gaps.get(block.start),
            at_page_top=gaps.get(block.start) is None,
        )
        for block in blocks
    ]

    first_l1 = next((i for i, level in enumerate(levels) if level == 1), len(blocks))
    flatten_preamble = (
        first_l1 < len(blocks)
        and not _preamble_keeps_sections(levels, [b.text for b in blocks], first_l1)
    )

    root = Section(title="", level=0)
    stack: list[Section] = [root]

    for i, block in enumerate(blocks):
        level = levels[i]

        # 目录行：内容在正文里都有，留在索引里只会污染检索
        if _DOT_LEADER_RE.search(block.text):
            continue

        if level is None or (flatten_preamble and i < first_l1):
            stack[-1].blocks.append(block)
            continue

        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()

        node = Section(
            title=patterns.normalize(block.text),
            level=level,
            page=block.page,
            heading=block,
        )
        stack[-1].children.append(node)
        stack.append(node)

    return root


def iter_sections(root: Section, prefix: tuple[str, ...] = ()) -> Iterator[tuple[Section, str]]:
    """深度优先遍历，产出 (节点, "第X节 > 一、xxx" 形式的路径)。"""
    for child in root.children:
        path = prefix + (child.title,)
        yield child, " > ".join(path)
        yield from iter_sections(child, path)


class HeadingChunker:
    """S1：按章节切块。

    每个章节的正文单独成块；超过 target_size 时只在该节内部按行边界继续切，
    绝不跨节——跨节会把两个不相干的小节粘进同一个向量。

    第一个 1 级标题之前的内容（封面、重要提示、目录）统一标为「前言」。
    """

    name = "heading"

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config or SplitConfig()

    def split(self, doc: Document, blocks: Sequence[Block]) -> list[Chunk]:
        root = build_tree(blocks, config=self.config)
        chunks: list[Chunk] = []

        if root.blocks:
            chunks.extend(self._pack(doc, root.blocks, PREAMBLE_SECTION))

        for section, path in iter_sections(root):
            if not section.blocks:
                continue
            # 从自己的标题行开始：标题是真实文本、真实偏移，既提供上下文，
            # 又让相邻块在原文中首尾相接（否则标题行会成为块之间的空洞）
            body: list[Block] = [section.heading] if section.heading else []
            body.extend(section.blocks)
            chunks.extend(self._pack(doc, body, path))

        return merge_small(doc, chunks, self.config)

    def _split_table(self, doc: Document, block: Block, section: str) -> list[Chunk]:
        """表格默认整块；超过 max_size 的巨型财务报表按行切。

        切出来的每一段仍是 doc.text 的真实切片（不拼表头，否则破坏 invariant）；
        表头通过 meta["table_header"] 带出去，由 indexer 在生成向量时前置。
        """
        text = block.text
        if len(text) <= self.config.max_size:
            return [self._make(doc, [block], section)]

        lines = text.split("\n")
        header = "\n".join(lines[:2])  # 表头 + 分隔线
        body = lines[2:]
        if not body:
            return [self._make(doc, [block], section)]

        groups: list[list[str]] = []
        buf: list[str] = []
        length = 0
        for line in body:
            if buf and length + len(line) + 1 > self.config.target_size:
                groups.append(buf)
                buf, length = [], 0
            buf.append(line)
            length += len(line) + 1
        if buf:
            groups.append(buf)

        chunks: list[Chunk] = []
        start = block.start
        for index, group in enumerate(groups):
            body_text = "\n".join(group)
            end = start + (len(header) + 1 if index == 0 else 0) + len(body_text)
            chunk_text = doc.text[start:end]
            chunks.append(Chunk(
                chunk_id=make_chunk_id(doc.doc_id, start, chunk_text),
                doc_id=doc.doc_id,
                text=chunk_text,
                start=start,
                end=end,
                page=block.page,
                section=section,
                meta={"table_header": header, "table_part": index + 1, "table_parts": len(groups)},
                kind="table",
            ))
            start = end + 1

        return chunks

    def _pack(self, doc: Document, blocks: Sequence[Block], section: str) -> list[Chunk]:
        """把一节的正文打包成若干块。

        断块规则：
          1. 块不连续（目录行被剔除留下的空洞）—— 必须断，否则切片会把空洞包进来；
          2. 缓冲区将超出 target 时，**回头找最后一个句末标点**切在那里，
             尾部挪到下一块。这样块长不超 target，又尽量以完整句子收尾；
             找不到合适的句号（表格行没有标点）才在缓冲区末尾硬断。

        不做「往后等句号」：遇到表格会一路撑到 max_size，实测 p90 从 520 涨到 945。
        """
        target = self.config.target_size
        out: list[Chunk] = []
        buf: list[Block] = []
        length = 0

        for block in blocks:
            if block.kind == "table":
                # 表格原子化：前后都断开，整表单独成块，绝不参与凑长度。
                # 否则一张 5 列的表会被拦腰切开，列名和数据分家。
                if buf:
                    out.append(self._make(doc, buf, section))
                    buf, length = [], 0
                out.extend(self._split_table(doc, block, section))
                continue

            if buf and (block.start != buf[-1].end + 1 or length + len(block.text) > target):
                if block.start != buf[-1].end + 1:
                    cut = len(buf)  # 不连续：整体切出，不回溯
                else:
                    cut = self._cut_index(buf)
                head, tail = buf[:cut], buf[cut:]
                if head:
                    out.append(self._make(doc, head, section))
                buf = tail
                length = sum(len(b.text) for b in tail)

            buf.append(block)
            length += len(block.text)

        if buf:
            out.append(self._make(doc, buf, section))
        return out

    def _cut_index(self, buf: Sequence[Block]) -> int:
        """在当前缓冲区里挑切点：尽量靠后，但前面部分不能短于 min_size。

        返回切点之后的下标；找不到句子边界就返回 len(buf)（硬断）。
        """
        min_size = self.config.min_size
        cuts: list[tuple[int, int]] = []
        length = 0
        for i, block in enumerate(buf):
            length += len(block.text)
            if block.text.rstrip().endswith(_SENTENCE_ENDS):
                cuts.append((i + 1, length))

        for index, prefix_len in reversed(cuts):
            if prefix_len >= min_size:
                return index
        return len(buf)

    @staticmethod
    def _make(doc: Document, buf: Sequence[Block], section: str) -> Chunk:
        start = buf[0].start
        end = buf[-1].end
        text = doc.text[start:end]
        return Chunk(
            chunk_id=make_chunk_id(doc.doc_id, start, text),
            doc_id=doc.doc_id,
            text=text,
            start=start,
            end=end,
            page=buf[0].page,
            section=section,
            kind=buf[0].kind,
        )
