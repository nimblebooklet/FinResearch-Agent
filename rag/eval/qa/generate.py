"""出题：把候选事实变成自然语言问题。

关键约束：**只把「公司/年份/指标」给模型，不给数值**。
模型不知道答案，就不可能把答案写进题目里——这是防泄题最省事的办法。

出题用 DeepSeek，校验用 GLM，两个家族，避免自己出题自己判。
"""

from __future__ import annotations

import re

from llm.client import ChatClient
from rag.eval.qa.harvest import Candidate, growth_answer

__all__ = ["generate_single", "generate_growth", "paraphrase", "clean_question"]

_SINGLE_PROMPT = """你是财报分析专家，正在为一个检索系统出题。
公司：{company}
年份：{year}
指标：{metric}

请写一个询问具体数值的中文问题。硬性要求：
1. 必须是「……是多少？」或「……为多少？」的问法
2. 只问 {year} 年这一个数，不得问变化、趋势、原因、特点、表现
3. 不得出现任何具体数值（年份除外）
4. 不超过 25 个字，只输出问题本身，不要解释，不要加引号"""

_GROWTH_PROMPT = """你是财报分析专家，正在为一个检索系统出题。
公司：{company}
指标：{metric}
比较年份：{year_old} 与 {year_new}

请写一个询问「增长率 / 变化幅度」的中文问题，答案是一个百分比。硬性要求：
1. 必须包含「增长」「变化幅度」或「增减」字样
2. 不得出现任何具体数值（年份除外）
3. 不超过 30 个字，只输出问题本身，不要解释，不要加引号"""

_PARAPHRASE_PROMPT = """把下面这个问题改写成更口语的说法，事实不能变：
{question}

要求：不超过 25 个字，以问号结尾，只输出改写后的问题。"""


def clean_question(text: str) -> str:
    """去掉引号、前缀、多行，只留第一句问句。"""
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = line.strip().strip('"“”\'')
    line = re.sub(r"^(问题|问)[：:]\s*", "", line)
    if not line.endswith(("？", "?")):
        line = line.rstrip("。.！!") + "？"
    return line


def generate_single(client: ChatClient, cand: Candidate) -> str:
    prompt = _SINGLE_PROMPT.format(company=cand.company, year=cand.year, metric=cand.metric)
    return clean_question(client.chat([{"role": "user", "content": prompt}], temperature=0.4, max_tokens=80))


def generate_growth(client: ChatClient, cand: Candidate) -> str:
    prompt = _GROWTH_PROMPT.format(
        company=cand.company, metric=cand.metric, year_old=cand.year_old, year_new=cand.year
    )
    return clean_question(client.chat([{"role": "user", "content": prompt}], temperature=0.4, max_tokens=80))


def paraphrase(client: ChatClient, question: str) -> str:
    prompt = _PARAPHRASE_PROMPT.format(question=question)
    return clean_question(client.chat([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=80))


def answer_of(cand: Candidate) -> tuple[str, str]:
    """返回 (答案文本, 期望数值串)。增长率由程序算。"""
    if cand.kind == "growth":
        rate = growth_answer(cand)
        return f"{rate}（{cand.year_old} 到 {cand.year}）", rate.rstrip("%")
    unit = cand.unit or ""
    return f"{cand.value} {unit}".strip(), cand.value
