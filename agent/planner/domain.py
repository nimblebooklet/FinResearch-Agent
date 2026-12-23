"""仅使用文档目录和用户约束构建规划上下文。"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from agent.tools.registry import TOOLS
from rag.calculator import RATIOS

DATA = json.loads(Path(__file__).with_name("domain.json").read_text(encoding="utf8"))
DIMS = DATA["dimensions"]
GROWTH = DATA["growth"]
METRICS = {m for d in DIMS.values() for m in d["metrics"]}
NARRATIVE = {"风险因素", "应对措施", "主营业务", "发展规划", "管理层讨论与分析"}
ALLOWED = set(TOOLS) & {"search_documents", "get_evidence", "calculate_financial"}


def catalog(index: Path) -> dict[str, str]:
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf8"))
    return {d["doc_id"]: d["title"] for d in manifest["docs"]}


def aliases(name):
    return [name, *DATA["aliases"].get(name, [])]


def canonical(name):
    return next((k for k in DATA["aliases"] if name in aliases(k)), name)


def documents(company, titles):
    return [k for k, title in titles.items() if any(a in title for a in aliases(company))]


def periods(query):
    years = set(re.findall(r"(?:19|20)\d\d", query))
    for start, end in re.findall(r"((?:19|20)\d\d)年?\s*[-至到—~]\s*((?:19|20)\d\d)", query):
        if int(end) - int(start) > 9 or int(end) < int(start):
            raise ValueError("请将研究区间限定在连续十年内，并确认起止年份。")
        years.update(str(i) for i in range(int(start), int(end)+1))
    if len(years) > 10:
        raise ValueError("请将研究期间限定在十年内。")
    relative = re.search(r"(?:近|过去|最近)[一二三四五六七八九十\d]+年|去年|今年", query)
    if relative and not years:
        return [relative[0]]
    return sorted(years) or ["报告期"]


@dataclass
class Context:
    query: str
    titles: dict[str, str]
    companies: list[str]
    periods: list[str]
    scopes: list[str | None]
    required: list[str]

    @classmethod
    def build(cls, query, decision, titles, doc_id=None):
        if doc_id is not None:
            titles = {doc_id: titles[doc_id]} if doc_id in titles else {}
        companies = {canonical(c) for c in decision.companies if c in query}
        for name in DATA["aliases"]:
            if any(a in query for a in aliases(name)):
                companies.add(name)
        if not companies and doc_id and titles:
            companies.update(k for k in DATA["aliases"] if documents(k, titles))
        scoped = re.sub(r"归属于母公司(?:股东|所有者)的净利润", "归母净利润", query)
        scopes = [s for s in ("合并", "母公司") if s in scoped]
        required = [k for k, d in DIMS.items() if re.search(d["match"], query, re.I)]
        return cls(query, titles, sorted(companies), periods(query), scopes or [None], required)

    def prompt_data(self):
        from agent.planner.priorities import requested
        focus = self.required or list(DIMS)
        return {
            "原问重点": requested(self.query),
            "规划原则": "优先直接披露的周转率。未要求复算时不为周转率另设基础数据任务。"
                        "存货账面余额、跌价准备、账面净值须分开，营业总收入与营业收入、"
                        "归母净利润与净利润也须分开。补充资料并入相关任务。",
            "用户问题": self.query, "已识别公司": self.companies, "限定文档": self.titles,
            "期间": self.periods, "口径": self.scopes, "必须覆盖": self.required,
            "参考": {k: DIMS[k] for k in focus},
            "关联维度可选指标": {k: d["metrics"] for k, d in DIMS.items() if k not in focus},
            "允许工具": sorted(ALLOWED), "可推导同比": GROWTH,
            "只查披露值": [m for m in DATA["disclosure"] if m not in RATIOS],
            "披露优先，操作数充分时可推导": list(RATIOS),
        }
