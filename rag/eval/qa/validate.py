"""题目校验：四道程序闸门 + 一道交叉验证。

闸门（不通过直接丢弃）：
  1. 可溯源：needle 在该块里出现
  2. 唯一性：needle 在全库只出现一次（gold 不会指向多个块）
  3. 不泄题：题目文本里没有答案的数字
  4. 形如问题：长度合理、以问号结尾

交叉验证（不计入丢弃，只标记）：
  让另一个模型只看该块回答问题，数字对不上就标 needs_review。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from llm.client import ChatClient
from rag.retriever.base import IndexedChunk

__all__ = ["CheckResult", "check", "cross_check"]

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_DIGITS_RE = re.compile(r"\D")

# 单点数值题不能问「变化/趋势/特点」，否则问的是定性，答案是数字
_SINGLE_BAD = ("变化", "趋势", "特点", "表现", "原因", "如何", "增减", "同比", "相比")
# 增长题必须问「增长/变化幅度」，否则答案（百分比）和问题对不上
_GROWTH_GOOD = ("增长", "变化", "幅度", "增减", "同比", "相比")

_CHECK_PROMPT = """只根据下面的资料回答问题。如果资料里没有相关信息，回答“无法确定”。
资料：
{context}

问题：{question}

只输出答案，不要解释。"""


@dataclass(frozen=True, slots=True)
class CheckResult:
    ok: bool
    reason: str = ""


def _digits(text: str) -> str:
    return _DIGITS_RE.sub("", text)


def check(
    question: str,
    needle: str,
    chunk_text: str,
    global_counts: dict[str, int],
    *,
    kind: str = "single",
) -> CheckResult:
    if not (5 <= len(question) <= 40):
        return CheckResult(False, f"长度异常 {len(question)}")
    if not question.endswith(("？", "?")):
        return CheckResult(False, "不是问句")

    # 题型与句式必须匹配
    if kind == "single" and any(word in question for word in _SINGLE_BAD):
        return CheckResult(False, "单点题问了定性/变化")
    if kind == "growth" and not any(word in question for word in _GROWTH_GOOD):
        return CheckResult(False, "增长题没问增长率")

    if needle not in chunk_text:
        return CheckResult(False, "needle 不在块内")
    if global_counts.get(needle, 0) != 1:
        return CheckResult(False, f"needle 出现 {global_counts.get(needle, 0)} 次，不唯一")

    # 泄题检查：题目里不能出现答案的数字串
    if _digits(needle) and _digits(needle) in _digits(question):
        return CheckResult(False, "题目里含答案数字")

    return CheckResult(True)


def cross_check(client: ChatClient, question: str, expected: str, chunk_text: str) -> bool:
    """让另一个模型只看这一块作答，判断数字是否对得上。"""
    context = chunk_text[:2000]
    prompt = _CHECK_PROMPT.format(context=context, question=question)
    try:
        answer = client.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120)
    except Exception:
        return False

    expected_value = float(expected.replace(",", "")) if expected.replace(",", "").replace(".", "").isdigit() else None
    numbers = _NUM_RE.findall(answer)
    if expected_value is None:
        return expected.strip("%") in answer
    for token in numbers:
        try:
            value = float(token.replace(",", ""))
        except ValueError:
            continue
        if abs(value - expected_value) < max(1.0, abs(expected_value) * 1e-4):
            return True
    return False


def build_global_counts(chunks: list[IndexedChunk]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in chunks:
        for token in _NUM_RE.findall(item.chunk.text):
            counts[token] = counts.get(token, 0) + 1
    return counts
