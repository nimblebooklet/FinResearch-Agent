"""切块质量的自动检查（抽检的第一层，M2.6）。

这六条检查不需要模型、不需要网络，秒级跑完全量，改完 chunker 立刻能跑一遍。
它们抓的是「不报错但结果错」的问题——这类问题靠眼睛看 20 个样本是发现不了的。

对应方案卡里的验收项：
  cut_start          块从半句开始（切断了句子）
  table_no_header    表格块没有表头
  table_no_separator 表格块没有 markdown 分隔线
  table_no_section   表格块没有章节归属
  table_leak         正文块里混进了表格 markdown
  gap                原文有一段没被任何块覆盖（可能是静默丢内容）
  duplicate          同一个块出现两次
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from rag.schema import Chunk, Document

__all__ = ["Issue", "check_chunks", "uncovered_spans", "coverage_ratio"]

# 块首出现这些字符，说明是从半句中间切开的
_BAD_START = "，。、；：）】》”’%,.;:?!)]}"

# 未覆盖区间超过这个长度才报警：标题行、目录行本来就不在块里，短缺口是正常的
_GAP_ALERT = 300

# 目录行的省略号引导符：这些行是我们主动剔除的，不算「内容丢失」
_DOT_LEADER = re.compile(r"[.．]{4,}|…{3,}")


@dataclass(frozen=True, slots=True)
class Issue:
    """一条检查结果。"""

    code: str
    detail: str
    chunk_id: str = ""


def uncovered_spans(doc: Document, chunks: Sequence[Chunk]) -> list[tuple[int, int]]:
    """返回 doc.text 中没有任何 chunk 覆盖的区间。"""
    intervals = sorted((c.start, c.end) for c in chunks)
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    spans: list[tuple[int, int]] = []
    pos = 0
    for start, end in merged:
        if start > pos:
            spans.append((pos, start))
        pos = max(pos, end)
    if pos < len(doc.text):
        spans.append((pos, len(doc.text)))
    return spans


def coverage_ratio(doc: Document, chunks: Sequence[Chunk]) -> float:
    """被 chunk 覆盖的字符占全文的比例。"""
    if not doc.text:
        return 1.0
    covered = sum(end - start for start, end in sorted(
        (c.start, c.end) for c in chunks
    ))
    # 允许重叠导致的重复计数，先只做粗略估计
    return min(1.0, covered / len(doc.text))


def check_chunks(doc: Document, chunks: Sequence[Chunk]) -> list[Issue]:
    """跑全部六条检查，返回问题清单（空列表 = 通过）。"""
    issues: list[Issue] = []

    for chunk in chunks:
        text = chunk.text

        if text and text[0] in _BAD_START:
            issues.append(Issue("cut_start", f"块首是标点: {text[:24]!r}", chunk.chunk_id))

        if chunk.kind == "table":
            part = int(chunk.meta.get("table_part", 1))
            head = "\n".join(text.splitlines()[:3])
            # 表题吸收后，块首可能是「（一）主要会计数据」这类说明行，
            # 所以只要求前几行里出现过表格行，不要求第一行就是 "|"
            if not any(line.startswith("|") for line in head.splitlines()):
                issues.append(Issue("table_no_header", f"表格块没有表头行: {text[:24]!r}", chunk.chunk_id))
            # 分隔线只在第 1 段要求；后续段原本就只有数据行，表头存在 meta 里
            if part == 1 and "| --- |" not in text:
                issues.append(Issue("table_no_separator", f"缺少分隔线: {text[:24]!r}", chunk.chunk_id))
            if not chunk.section:
                issues.append(Issue("table_no_section", f"表格块无 section: {text[:24]!r}", chunk.chunk_id))
        elif "| --- |" in text:
            issues.append(Issue("table_leak", f"正文块混入表格: {text[:24]!r}", chunk.chunk_id))

    # 重复块
    seen_ids: dict[str, int] = {}
    seen_texts: dict[str, int] = {}
    for chunk in chunks:
        seen_ids[chunk.chunk_id] = seen_ids.get(chunk.chunk_id, 0) + 1
        key = chunk.text.strip()
        if key:
            seen_texts[key] = seen_texts.get(key, 0) + 1
    for chunk_id, count in seen_ids.items():
        if count > 1:
            issues.append(Issue("duplicate", f"chunk_id 重复 {count} 次", chunk_id))
    for text, count in seen_texts.items():
        if count > 1:
            issues.append(Issue("duplicate", f"文本重复 {count} 次: {text[:24]!r}", ""))

    # 未覆盖区间（目录行是主动删的，跳过）
    for start, end in uncovered_spans(doc, chunks):
        if end - start <= _GAP_ALERT:
            continue
        snippet_text = doc.text[start:end]
        if _DOT_LEADER.search(snippet_text):
            continue
        snippet = doc.text[start:start + 30].replace("\n", " / ")
        issues.append(Issue("gap", f"未覆盖 {end - start} 字: {snippet!r}", ""))

    return issues
