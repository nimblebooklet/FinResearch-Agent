"""模板与输入分离，修复时仅追加本地校验提示，不回传模型错误原文。"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from rag.compressor import CompressedEvidence

Task = Literal["fact", "analysis", "operands"]
_PROMPTS = Path(__file__).with_name("prompts")


@lru_cache(maxsize=3)
def _system(task: Task) -> str:
    if task not in ("fact", "analysis", "operands"):
        raise ValueError("未知的生成任务")
    return "\n\n".join(
        (_PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()
        for name in ("system", task)
    )


def build_messages(
    task: Task, query: str, evidence: dict[str, CompressedEvidence], *,
    budget_exhausted: bool, correction: str = "",
) -> list[dict[str, str]]:
    system = _system(task)
    if correction:
        system += f"\n上一份结果未通过校验。请重新输出完整对象。需要修正的问题为 {correction}"
    data = {
        "query": query,
        "budget_exhausted": budget_exhausted,
        "evidence": [{"evidence_id": key, "text": item.text} for key, item in evidence.items()],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]
