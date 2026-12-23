"""研究上下文中的报表口径只允许来自原始表题。"""

import re
from dataclasses import replace

from rag.compressor import EvidenceSpan
from rag.generator import Status
from rag.generator.citation import bind_citations, evidence_index

TITLE = re.compile(r"^(合并|母公司)(?:资产负债表|利润表|现金流量表)$", re.M)
SCOPE = re.compile(r"合并|母公司")
DERIVED = re.compile(r"自行计算|计算得出|测算得出|据此计算|由.{1,20}计算所得")


def title_index(chunks):
    """逐块扫描财务报表正文。表题与数据之间只允许紧邻表头、日期、单位和表格行。"""
    previous = active = None
    titles = {}
    for c in sorted(chunks, key=lambda c: (c.doc_id, c.start)):
        if (not previous or c.doc_id != previous.doc_id or c.section != previous.section
                or c.start != previous.end+1 or c.page-previous.page not in (0, 1)):
            active = None
        previous = c
        if not c.section.endswith("财务报表"):
            active = None
            continue
        for m in re.finditer(r"[^\n]+", c.text):
            line = m[0].strip()
            if TITLE.fullmatch(line):
                active = EvidenceSpan.take(c, m.start(), m.end())
            elif line.startswith("|") and active:
                if c.page-active.page > 4 or (
                    line.startswith("| 项目") and c.start-active.start > 300
                ):
                    active = None
                else:
                    titles[c.chunk_id] = active
            elif line and not re.match(r"^(?:20\d\d年|单位[：:]|编制单位[：:])", line):
                active = None
    return titles


def label(ref, titles):
    title = titles.get(ref.chunk_id)
    if not title or TITLE.search(ref.text):
        return ref
    return replace(ref, text=title.text+"\n"+ref.text, spans=(title, *ref.spans),
                   token_count=ref.token_count+len(title.text)+1)


def scope_of(ref):
    # A title following a financial row belongs to the next statement.
    raw = "\n".join(s.text for s in ref.spans)
    first_row = re.search(r"^\|[^\n]*\d[\d,.]*\s*\|", raw, re.M)
    return set(TITLE.findall(raw[:first_row.start()] if first_row else raw))


def guard(result, ctx, requested):
    """拒绝引用不支持的报表口径，保留其余已校验条目。"""
    index = evidence_index(ctx)
    answer = result.generated

    def valid(item):
        refs = [index[i] for i in item.evidence_ids]
        scopes = set().union(*(scope_of(e) for e in refs))
        text = getattr(item, "text", getattr(item, "scope", ""))
        if DERIVED.search(text):
            return False
        for ratio in re.findall(r"\d+(?:\.\d+)?(?=倍)", text):
            pattern = rf"(?<![\d.]){re.escape(ratio)}(?![\d.])"
            if not any(re.search(pattern, s.text) for e in refs for s in e.spans):
                return False
        # “未标明合并或母公司口径”属于限制说明，不能据此认定口径。
        asserted = set(SCOPE.findall(re.split(
            r"(?:未标明|未明确|未注明|未披露|无法确认|无法判断|无法确定)", text
        )[0]))
        if scopes and asserted and not asserted <= scopes:
            return False
        if requested and (scopes != requested or asserted - requested):
            return False
        if asserted and not scopes:
            if any("|" in span.text for e in refs for span in e.spans):
                return False
            return all(any(re.search(scope+r"(?:口径|报表|财务|利润表|现金流量表|资产负债表)",
                                     span.text)
                           for e in refs for span in e.spans) for scope in asserted)
        return True

    if any(not valid(op) for op in answer.operands):
        raise ValueError("操作数口径缺少原文支持")
    kept = tuple(c for c in answer.claims if valid(c))
    if len(kept) == len(answer.claims):
        return result
    notes = [s for s in answer.limitations if not DERIVED.search(s)]
    answer = replace(answer, claims=kept, status=Status.PARTIAL if kept else Status.INSUFFICIENT,
                     limitations=(*notes, "部分结论的口径或推算依据无法核实，已移除。"))
    return replace(result, generated=bind_citations(answer, index))
