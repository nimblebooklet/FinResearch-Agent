import re

from agent.router.schema import RouteDecision, RouterInput
from rag.router import Task, route

HELP = (
    "我是财报研究助手。可以查找财报原文、分析经营变化、计算同比增幅，并列出引用。"
    "例如，试试问“贵州茅台2024年合并营业总收入较2023年增长多少？”"
)
CLARIFY = "请补充公司或文档、期间和想了解的指标。需要单一结果时，请注明合并或母公司口径。"
_SOCIAL = re.compile(
    r"(?:你好呀?|您好|嗨|早上好|晚上好|早安|晚安|hi|hello|在吗|谢谢你?|再见|拜拜)", re.I
)
_HELP = re.compile(r"(?:你是谁|你能做什么|你会什么|你有什么功能|介绍一下你自己|帮助|help)", re.I)
_TERM = r"[\u4e00-\u9fffA-Za-z]{2,12}"
_DEFINITION = re.compile(rf"(?:什么是{_TERM}|{_TERM}的定义)")
_FINANCIAL = re.compile(
    r"年报|财报|招股|报表|文档|报告|原文|披露|公司|合并|营收|收入|利润|资产|负债|"
    r"存货|应收|毛利|净利|现金流|货币资金|折旧|研发|费用|成本|同比|环比|股东|"
    r"经营|盈利|偿债|投资|风险|股价|证券|(?:19|20)\d{2}|多少[万亿]?元"
)

REPORT = re.compile(
    r"(?:生成|整理成|撰写|编写|出具|输出|制作|写|做|给我|提供).{0,45}(?:报告|研报)"
    r"(?!中|里|的|披露|列示)|(?:研究报告|分析报告|研报)$"
)
COMPLEX = re.compile(
    r"综合分析|深入研究|深度分析|综合评价|全面分析|多维|系统性分析|横向对比|"
    r"(?:近|过去|最近|连续)[三四五六七八九十3-9]年|多年趋势|"
    r"(?:对比|比较|哪家).*(?:两家|公司|与|和|、|及)|(?:两家|哪家|跨公司).*(?:对比|比较|更)"
)
DIMENSIONS = re.compile(r"盈利能力|偿债能力|营运能力|现金流|经营风险|成长性|盈利质量")


def rules(req: RouterInput) -> RouteDecision | None:
    text = re.sub(r"\s+", "", req.query).strip("！!。？?，,~～")
    kind = route(req.query, req.task)
    if req.mode in ("fast", "deep") or req.task != "auto":
        path = "deep_research" if req.mode == "deep" else "fast"
        if req.mode == "deep" and req.task == "auto" and kind == Task.FACT:
            kind = Task.ANALYSIS
        return RouteDecision(kind.value, "manual", path, "explicit")
    if not req.doc_id:
        if _SOCIAL.fullmatch(text):
            reply = "你好！" + HELP
            if text in ("谢谢", "谢谢你", "再见", "拜拜", "晚安"):
                reply = "不客气，随时可以继续提问。"
            return RouteDecision("chat", "rule", "chat", "social", reply)
        if _HELP.fullmatch(re.sub(r"^(?:你好呀?|您好|嗨)[，,！!。]*", "", text)):
            return RouteDecision("chat", "rule", "chat", "help", HELP)
        if re.match(r"^(?:它|这家|该公司|那家|上面|刚才|上一条|上个问题|那去年|那前年"
                    r"|继续上次|去年呢|那今年|算一下增长率$)", text):
            return RouteDecision("clarify", "rule", "clarify", "missing_context", CLARIFY)
        if _DEFINITION.fullmatch(text) and not re.search(r"公司|文档|招股|披露|原文", text):
            return RouteDecision("chat", "rule", "chat", "definition")
    if REPORT.search(text) and not re.search(r"不(?:要|用|需要).{0,8}(报告|研报)", text):
        return RouteDecision("analysis", "rule", "deep_research", "report_request")
    research = re.search("分析|研究|对比|比较", text)
    if research and (re.search("原因|归因|为何|为什么", text)
                     or ("研究" in text and DIMENSIONS.search(text))
                     or ("母公司" in text and "合并" in text)
                     or (len(set(re.findall(r"(?:19|20)\d{2}", text))) > 1
                         and re.search("和|与|及|、|变化|趋势", text))):
        return RouteDecision("analysis", "rule", "deep_research", "complex")
    if COMPLEX.search(text) or (len(set(DIMENSIONS.findall(text))) >= 2
                                and re.search("分析|研究|评价|评估", text)):
        return RouteDecision("analysis", "rule", "deep_research", "complex")
    qualitative = re.search(r"增长质量|增长动力|增长空间|可持续|怎么看|如何评价", text)
    if req.doc_id or (kind == Task.CALCULATION and not qualitative):
        return RouteDecision(kind.value, "rule", "fast", "scoped_or_calculation")
    if _FINANCIAL.search(text) and re.search(
        r"多少|哪页|页码|列出|是多少|几元|为几|披露了什么|查询|查一下|数值|余额$|金额$", text
    ):
        return RouteDecision(kind.value, "rule", "fast", "lookup")
    return None
