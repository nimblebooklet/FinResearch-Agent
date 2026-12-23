"""每次按实际拼好的整段上下文计费，计入引用标签、空白和分隔符。"""

import math
import re
from collections.abc import Callable

from rag.compressor.base import CompressedEvidence, TokenCounter

_TOKEN = re.compile(r"[0-9]{1,3}|[A-Za-z]{1,4}|[ \t]{1,4}|.", re.DOTALL)


class HeuristicTokenCounter:
    """中文、标点按单字符，数字每三位、英文和横向空白每四位估算。"""

    def count(self, text: str) -> int:
        return len(_TOKEN.findall(text))


def effective_limit(counter: TokenCounter, limit: int, margin: float) -> int:
    if type(limit) is not int or limit < 0:
        raise ValueError("max_tokens 必须是非负整数")
    if isinstance(counter, HeuristicTokenCounter):
        return math.floor(limit * (1 - margin))
    return limit


def render(evidences: list[CompressedEvidence]) -> str:
    return "\n\n".join(e.text for e in evidences)


def allocate(
    plans: list[tuple[CompressedEvidence, CompressedEvidence]],
    limit: int,
    count: Callable[[str], int],
) -> tuple[list[CompressedEvidence], bool]:
    """第一轮分配核心，第二轮依次尝试补回邻句。单个证据的表头与数据行不可拆。"""
    selected = []
    upgrades = []
    exhausted = False
    for core, expanded in plans:
        if count(render([*selected, core])) > limit:
            exhausted = True
            continue
        if core != expanded:
            upgrades.append((len(selected), expanded))
        selected.append(core)
    for i, expanded in upgrades:
        trial = selected.copy()
        trial[i] = expanded
        if count(render(trial)) <= limit:
            selected = trial
        else:
            exhausted = True
    return selected, exhausted
