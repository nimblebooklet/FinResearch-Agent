"""统一提示证据缺口。未检索到不等于原文没有披露。"""
import re

from agent.planner.domain import DATA, aliases
from rag.generator import GeneratedAnswer, Status
from rag.result import RAGResult
from rag.router import Task


def request(status, missing=()):
    if status == "ambiguous":
        return "请明确期间及报表口径，例如合并报表、母公司报表或分别列示。"
    if status == "conflict":
        return "请补充权威报表原页及口径说明，以便核对冲突数据。"
    if status == "missing_documents":
        return "请上传对应公司和期间的财报，或指定已收录的文档。"
    if status in ("insufficient", "partial"):
        target = "、".join(dict.fromkeys(missing))
        if target:
            return f"请补充{target}的原文，包含期间、口径及相关单位。"
        return "请补充缺失指标的原文，注明公司、期间、报表口径及单位。"
    return ""


def missing_subject(query, titles):
    """仅处理简单的“公司名+年份+指标”查询。复杂主体交由规划器识别。"""
    if not isinstance(titles, dict) or not titles:
        return
    cleaned = re.sub(r"^(?:请问|请查询|查询|查一下|研究|分析|比较|请分析|请研究)",
                     "", query.strip())
    m = re.match(r"^([\u4e00-\u9fffA-Za-z]{2,20})(?:19|20)\d\d年", cleaned)
    if not m:
        return
    name = m[1]
    if (any(name in title for title in titles.values()) or
            any(a in name for k in DATA["aliases"] for a in aliases(k))
            or re.search("公司在|公司于|本公司|该公司|企业|报表|合并|母公司|年度|报告|财报|研究|"
                         "利润|收入|口径|计算|比较|披露|分析|增长|请|查询|现金|指标", name)):
        return
    return name


def no_document(query, task, retriever):
    from agent.evidence.fast import evidence_context
    titles = getattr(retriever, "doc_titles", None)
    if titles is not None and not titles:
        ctx, trace = evidence_context(query, task, None, ())
        answer = GeneratedAnswer(
            Status.MISSING_DOCUMENTS,
            limitations=(
                "知识库为空，尚未建立财报索引。请先在「财报知识库」上传 PDF 财报，"
                "或运行 `python -m rag.indexer.build` 建立本地索引后再提问。",
            ),
        )
        return RAGResult(query, Task(task), answer, trace), ctx
    name = missing_subject(query, titles)
    if name:
        ctx, trace = evidence_context(query, task, None, ())
        answer = GeneratedAnswer(Status.INSUFFICIENT, limitations=(
            f"当前目录未匹配到文档（{name}），信息不足。"+request("missing_documents"),))
        return RAGResult(query, Task(task), answer, trace), ctx
