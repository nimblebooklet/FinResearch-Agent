"""抽取式压缩。构建一次即可重复使用，不调用外部模型，不修改命中块。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from rag.compressor.base import (
    CompressedContext,
    CompressedEvidence,
    CompressionConfig,
    EvidenceSpan,
    TokenCounter,
)
from rag.compressor.budget import HeuristicTokenCounter, allocate, effective_limit, render
from rag.compressor.context import STATEMENT, UNIT, ContextIndex
from rag.compressor.table import extract_table
from rag.compressor.text import extract_text
from rag.retriever.base import IndexedChunk
from rag.schema import Hit

Mode = Literal["original", "budget", "extract", "full"]


def _body(spans: Sequence[EvidenceSpan], table: bool) -> str:
    """合并相交区间，非连续正文明确标出省略处。"""
    ordered = sorted(spans, key=lambda s: s.start)
    out = []
    end = -1
    for s in ordered:
        if s.end <= end:
            continue
        if end >= 0 and s.start > end:
            out.append("\n" if table else "\n…\n")
        out.append(s.text[max(0, end - s.start):])
        end = s.end
    return "".join(out)


Plan = tuple[CompressedEvidence, CompressedEvidence]


def _same_context(a: CompressedEvidence, b: CompressedEvidence) -> bool:
    return (a.doc_id, a.section, a.kind) == (b.doc_id, b.section, b.kind)


def _overlap(a: EvidenceSpan, b: EvidenceSpan) -> bool:
    start, end = max(a.start, b.start), min(a.end, b.end)
    return (a.page == b.page and start < end and
            a.text[start-a.start:end-a.start] == b.text[start-b.start:end-b.start])


class ExtractiveCompressor:
    def __init__(
        self,
        chunks: Sequence[IndexedChunk] = (),
        *,
        config: CompressionConfig | None = None,
        counter: TokenCounter | None = None,
    ) -> None:
        self.index = ContextIndex(chunks)
        self.config = config or CompressionConfig()
        self.counter = counter or HeuristicTokenCounter()

    def _combine(self, a: CompressedEvidence, b: CompressedEvidence) -> CompressedEvidence | None:
        if not _same_context(a, b):
            return None
        spans = tuple(dict.fromkeys(a.spans + b.spans))
        label, _, body = a.text.partition("\n")
        if body == b.text.partition("\n")[2]:
            if a.kind == "table" and not (
                any(STATEMENT.fullmatch(s.text.strip()) for s in a.spans)
                and any(UNIT.match(s.text.strip()) for s in a.spans)
            ):
                return None
            return replace(a, spans=spans)
        if a.kind == "text" and len(a.spans) == len(b.spans) == 1:
            if _overlap(a.spans[0], b.spans[0]):
                text = label + "\n" + _body(spans, False)
                return replace(a, text=text, spans=spans, token_count=self.counter.count(text))
        return None

    def _deduplicate(self, plans: list[Plan], limit: int) -> list[Plan]:
        """在预算分配前折叠重复证据，保留来源，优先保留高排名块的标签。"""
        unique: list[Plan] = []
        for core, extra in plans:
            for i, (other, expanded) in enumerate(unique):
                combined = self._combine(other, core)
                if combined is None or combined.token_count > limit:
                    continue
                extended = self._combine(expanded, extra)
                if extended is not None:
                    unique[i] = combined, extended
                    break
            else:
                unique.append((core, extra))
        return unique

    def _evidence(
        self, hit: Hit, rank: int, spans: list[EvidenceSpan], header: str = ""
    ) -> CompressedEvidence:
        chunk = hit.chunk
        title = self.index.titles.get(chunk.doc_id) or chunk.doc_id
        label = f"[E{rank}] {title} · 第{chunk.page}页"
        if chunk.section:
            label += f" · {chunk.section}"
        body = _body(spans, chunk.kind == "table")
        text = "\n".join(part for part in (label, header, body) if part)
        return CompressedEvidence(
            evidence_id=f"E{rank}", chunk_id=chunk.chunk_id, doc_id=chunk.doc_id,
            doc_title=title, page=chunk.page, section=chunk.section, kind=chunk.kind,
            text=text, spans=tuple(spans), rank=rank, score=hit.score, source=hit.source,
            token_count=self.counter.count(text), metadata_header=header,
        )

    def compress(
        self, query: str, hits: Sequence[Hit], *, max_tokens: int | None = None,
        mode: Mode = "full",
    ) -> CompressedContext:
        """默认 full。original、budget、extract 用于评测，original 不限制预算。"""
        if mode not in ("original", "budget", "extract", "full"):
            raise ValueError("无效的压缩模式")
        if not query.strip():
            raise ValueError("query 不能为空")
        cfg = self.config
        limit = effective_limit(self.counter, cfg.max_tokens if max_tokens is None else max_tokens,
                                cfg.safety_margin)
        originals = []
        plans = []
        seen = set()
        for rank, hit in enumerate(hits, 1):
            c = hit.chunk
            if not c.text.strip():
                continue
            header = c.meta.get("table_header", "")
            if header in c.text:
                header = ""
            raw = self._evidence(hit, rank, [EvidenceSpan.take(c)], header)
            originals.append(raw)
            if mode in ("original", "budget"):
                plans.append((raw, raw))
                continue
            if c.chunk_id in seen:
                continue
            seen.add(c.chunk_id)
            if c.kind == "table":
                ctx = self.index.table(c, cfg.context_lookback if mode == "full" else 0)
                spans = extract_table(query, c, ctx)
                item = self._evidence(hit, rank, spans, ctx.metadata_header)
                plans.append((item, item))
            else:
                core, extended = extract_text(query, c, cfg)
                item = self._evidence(hit, rank, core)
                extra = item if core == extended else self._evidence(hit, rank, extended)
                plans.append((item, extra))

        count = self.counter.count
        original = count(render(originals))
        if mode == "original":
            selected, exhausted = originals, False
        else:
            if mode == "full":
                plans = self._deduplicate(plans, limit)
            selected, exhausted = allocate(plans, limit, count)
        text = render(selected)
        used = count(text)
        return CompressedContext(
            query=query, evidences=tuple(selected), context_text=text, original_tokens=original,
            compressed_tokens=used, compression_ratio=1 - used / original if original else 0.0,
            token_count_method=type(self.counter).__name__, budget_exhausted=exhausted,
        )
