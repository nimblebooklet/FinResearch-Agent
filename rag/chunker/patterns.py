"""标题编号规则：只根据「文字长什么样」判断标题层级，不涉及字号。

设计要点（方案卡 #03 / M2.2）：
  1. 纯函数、零依赖，可以脱离 PDF 和图构建单测 —— 规则会反复调参，
     集中在这里改，不污染切分逻辑。
  2. 它只回答「这行像第几级标题」，不回答「它是不是标题」。
     是否真是标题，由 chunker 结合字号（大于正文）和长度（够短）判断。
  3. 已知会误报：Word 里「标题+正文」挤在同一行的 run-in 标题
     （如「（四）塑强品牌文化势能，赋能战略布局。围绕…」）也会命中 3 级，
     这类行靠「字号等于正文」在 chunker 侧被排除。
"""

from __future__ import annotations

import re

__all__ = ["level_of", "normalize", "number_of"]

_CN_NUM = "零〇一二三四五六七八九十百"
_AR_NUM = "0-9"
_NUM = f"{_CN_NUM}{_AR_NUM}"

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

# 1 级：第X节 / 第X章 / 第X篇 / 第X部分
_L1 = re.compile(rf"^第[{_NUM}]{{1,4}}(?:节|章|篇|部分)")
# 1 级（并列）：附录 / 附件
_L1_ALT = re.compile(rf"^(?:附录|附件)[{_NUM}]?")

# 2 级：一、  十二、
_L2 = re.compile(rf"^[{_CN_NUM}]{{1,4}}、")

# 3 级：（一） (一)
_L3 = re.compile(rf"^[（(][{_CN_NUM}]{{1,4}}[）)]")

# 4 级：1、 1． 1. —— 句点后不能紧跟数字，否则「1.5 亿元」会被误判
_L4 = re.compile(r"^[0-9]{1,2}[、．]|^[0-9]{1,2}\.(?![0-9])")

# 5 级：（1） (1)
_L5 = re.compile(r"^[（(][0-9]{1,2}[）)]")

# 取编号数值用的捕获版
_L1_NUM = re.compile(rf"^第([{_NUM}]{{1,4}})(?:节|章|篇|部分)")
_L2_NUM = re.compile(rf"^([{_CN_NUM}]{{1,4}})、")
_L3_NUM = re.compile(rf"^[（(]([{_CN_NUM}]{{1,4}})[）)]")
_L4_NUM = re.compile(r"^([0-9]{1,2})[、．]|^([0-9]{1,2})\.")
_L5_NUM = re.compile(r"^[（(]([0-9]{1,2})[）)]")

_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    (1, _L1),
    (1, _L1_ALT),
    (2, _L2),
    (3, _L3),
    (4, _L4),
    (5, _L5),
)


def normalize(text: str) -> str:
    """统一空白：全角空格、不换行空格统统转普通空格并去首尾。"""
    return text.replace("\u3000", " ").replace("\xa0", " ").strip()


def level_of(text: str) -> int | None:
    """返回这行文字看起来是第几级标题；不像标题则返回 None。

    Args:
        text: 一行文字（可以是只有编号的残行，如「第四节」）。

    Returns:
        1~5 的层级，或 None。
    """
    line = normalize(text)
    if not line:
        return None
    for level, pattern in _RULES:
        if pattern.match(line):
            return level
    return None


def _to_int(token: str) -> int | None:
    """「十二」-> 12，「一」-> 1，「13」-> 13。"""
    token = token.strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if "十" in token:
        left, _, right = token.partition("十")
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        if tens is None or ones is None:
            return None
        return tens * 10 + ones
    return _CN_DIGITS.get(token)


def number_of(text: str) -> int | None:
    """取标题编号的数值（用于校验同级标题的连续性）。

    「一、」-> 1，「十二、」-> 12，「（三）」-> 3，「第四节」-> 4。
    不是编号行则返回 None。
    """
    line = normalize(text)
    if not line:
        return None
    for pattern in (_L1_NUM, _L2_NUM, _L3_NUM):
        match = pattern.match(line)
        if match:
            return _to_int(match.group(1))
    match = _L4_NUM.match(line)
    if match:
        return _to_int(match.group(1) or match.group(2))
    match = _L5_NUM.match(line)
    if match:
        return _to_int(match.group(1))
    return None
