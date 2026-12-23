"""单轮任务分类。文档选择和任务分类互相独立。"""

import re
from enum import StrEnum


class Task(StrEnum):
    FACT = "fact"
    ANALYSIS = "analysis"
    CALCULATION = "calculation"


class Operation(StrEnum):
    GROWTH = "增长率"
    CHANGE = "增减额"
    DIFFERENCE = "差值"
    SHARE = "占比"


def operation(query: str) -> Operation | None:
    if re.search(r"占比|占.{0,30}(?:比例|百分比|多少|比重)", query):
        return Operation.SHARE
    if re.search(r"相差|差值|差额|差多少|减去", query):
        return Operation.DIFFERENCE
    if re.search(r"增减额|增加额|增长额|减少额|变动额|多了多少|少了多少", query):
        return Operation.CHANGE
    if re.search(r"(?:较|同比|增长|增加|减少|下降).*多少[万亿]?元", query):
        return Operation.CHANGE
    if re.search(r"同比|环比|增速|增幅|降幅|增长|下降|变化幅度|变动幅度|增加|减少", query):
        return Operation.GROWTH
    return None


def route(query: str, task: str = "auto") -> Task:
    if task != "auto":
        return Task(task)
    if re.search(r"为什么|为何|原因|分析|影响|风险|解释|综述|总结|趋势|如何看", query):
        return Task.ANALYSIS
    if re.search(r"披露的|列示的|表中给出|原文[中里]的", query) and "计算" not in query:
        return Task.FACT
    if operation(query):
        return Task.CALCULATION
    return Task.FACT


def multi_document(query: str) -> bool:
    # 跨主体请求不按单一质心过滤。不确定时让融合排序保留两边的证据。
    return bool(re.search(r"分别|各自|对比|比较|哪家|两家|各公司|跨公司|和|与|以及|、|vs", query, re.I))
