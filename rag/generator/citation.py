"""引用只来自本次输入。编号可以跳号，顺序取决于结论首次引用的位置。"""

from __future__ import annotations

import re
from dataclasses import replace

from rag.compressor import CompressedContext, CompressedEvidence
from rag.generator.base import GeneratedAnswer, InvalidResponse


def evidence_index(context: CompressedContext) -> dict[str, CompressedEvidence]:
    index = {}
    for evidence in context.evidences:
        eid = evidence.evidence_id
        if not re.fullmatch(r"E[1-9][0-9]*", eid) or eid in index:
            raise ValueError("输入证据编号格式错误或重复")
        if not evidence.text.strip():
            continue
        index[eid] = evidence
    return index


def bind_citations(
    result: GeneratedAnswer, index: dict[str, CompressedEvidence]
) -> GeneratedAnswer:
    ordered = dict.fromkeys(
        eid for item in (*result.claims, *result.operands) for eid in item.evidence_ids
    )
    if any(eid not in index for eid in ordered):
        raise InvalidResponse("引用编号不存在，请只使用输入中列出的 evidence_id")
    return replace(result, citations=tuple(index[eid] for eid in ordered))
