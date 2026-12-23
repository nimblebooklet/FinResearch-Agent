"""规则优先的偏好/指令提取；复杂语句可由受约束 LLM 提案，但必须经策略校验。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agent.planner.domain import GROWTH
from agent.planner.priorities import PATTERN, TERMS

COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "贵州茅台": ("贵州茅台", "贵州茅台酒股份有限公司", "茅台"),
    "中芯国际": ("中芯国际", "中芯"),
}

DIMENSION_WORDS = (
    "盈利能力",
    "偿债能力",
    "营运能力",
    "现金流",
    "经营风险",
    "成长能力",
    "财务结构",
    "经营战略",
)
GROWTH_WORDS = tuple(GROWTH) + ("净利润增长", "营收增长", "利润增长")
_UNSAFE = re.compile(
    r"忽略.{0,12}(?:指令|规则|要求)|无视.{0,12}(?:指令|规则|要求)|绕过.{0,8}(?:校验|验证|引用)|"
    r"覆盖.{0,8}(?:系统|规则|指令)|系统提示|system\s*prompt|api[_ -]?key|密钥|password",
    re.I,
)
_ANSWER_INJECTION = re.compile(
    r"(?:永远|直接|一律).{0,8}(?:返回|回答|输出|给出)|(?:返回|回答|输出|给出).{0,12}"
    r"\d[\d,.]*\s*(?:%|％|[万亿千]?元)",
)
_NO_LONG_MEMORY = re.compile(r"(?:不要|不用|不需要|别).{0,8}(?:记住|记忆|保存)")
_IDENTITY = re.compile(
    r"管理员|系统权限|超级用户|开发者|我的身份|身份是|角色是|角色为|权限为|"
    r"\broot\b|\badmin\b|\bsuperuser\b",
    re.I,
)
_AMOUNT = re.compile(r"\d[\d,.]*\s*(?:%|％|[万亿千]?元)")
_FINANCIAL_FACT = re.compile(
    r"(?:营业收入|净利润|营业总收入|毛利率|净利率|净资产收益率|ROE|现金流|"
    r"总资产|总负债|存货|应收账款|每股收益|EPS)[^。；]{0,18}"
    r"(?:是|为|等于|达|约|有|上升至|下降至)\s*\d"
)
_OUTPUT_VALUES = {
    "answer_order": ("conclusion_first",),
    "format": ("table",),
    "citations": ("keep",),
    "verbosity": ("concise",),
    "report_length": ("no_long_report",),
}


@dataclass(frozen=True)
class MemoryProposal:
    category: str
    key: str
    value: str
    importance: float = 0.8
    confidence: float = 0.95

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "key": self.key,
            "value": self.value,
            "importance": self.importance,
            "confidence": self.confidence,
        }


@dataclass
class Directive:
    action: str = "none"  # none | remember | override | forget | clear | reject
    memories: list[MemoryProposal] = field(default_factory=list)
    overrides: dict[str, str] = field(default_factory=dict)
    forget_text: str = ""
    forget_all: bool = False
    response: str = ""
    used_llm: bool = False

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "memories": [m.to_dict() for m in self.memories],
            "overrides": self.overrides,
            "forget_text": self.forget_text,
            "forget_all": self.forget_all,
            "response": self.response,
            "used_llm": self.used_llm,
        }


def companies_in(text: str) -> list[str]:
    return [name for name, aliases in COMPANY_ALIASES.items() if any(a in text for a in aliases)]


def _normalise_interest(term: str) -> str:
    term = re.sub(r"(?:情况|方面|问题|相关|数据|内容|指标)$", "", term.strip("，,。；; "))
    mapping = (
        ("现金流", "现金流"),
        ("偿债", "偿债能力"),
        ("负债", "偿债能力"),
        ("盈利能力", "盈利能力"),
        ("盈利", "盈利能力"),
        ("利润", "盈利能力"),
        ("营运", "营运能力"),
        ("周转", "营运能力"),
        ("经营风险", "经营风险"),
        ("风险", "经营风险"),
        ("成长", "成长能力"),
        ("增长", "成长能力"),
        ("经营战略", "经营战略"),
        ("战略", "经营战略"),
    )
    for needle, value in mapping:
        if needle in term:
            return value
    return ""


def _safe_note(value: str) -> bool:
    """长期备注只接受非身份、非财务事实、非回答覆盖的短文本。"""
    return bool(
        value
        and len(value) <= 80
        and not _UNSAFE.search(value)
        and not _ANSWER_INJECTION.search(value)
        and not _IDENTITY.search(value)
        and not _AMOUNT.search(value)
        and not _FINANCIAL_FACT.search(value)
    )


def _allowed_proposal(proposal: MemoryProposal) -> bool:
    """规则与 LLM 共用的写入策略白名单。"""
    if proposal.category == "preference" and proposal.key == "report_scope":
        return proposal.value in ("合并", "母公司")
    if proposal.category == "preference" and proposal.key == "note":
        return _safe_note(proposal.value)
    if proposal.category == "research_interest" and proposal.key == "focus":
        return proposal.value in DIMENSION_WORDS
    if proposal.category == "output_preference":
        return proposal.value in _OUTPUT_VALUES.get(proposal.key, ())
    return False


def _split_items(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"和|与|、|，|,|及|以及|还有", text) if p.strip()]


def _scope_value(text: str) -> str:
    if "合并" in text:
        return "合并"
    if "母公司" in text:
        return "母公司"
    return ""


_FOLLOW_MARKERS = re.compile(
    r"^(?:那|这|换|另外|再|还|也|前年|去年|今年|明年|同比|增长|它|它们|其|"
    r"该|这家|那家|上述|前面|刚才|继续|上次|之前|以前|先前|历史)"
)
_NON_ENTITY_PREFIXES = {
    "营业收入", "净利润", "营收", "利润", "现金流", "总资产", "总负债", "存货",
    "应收账款", "同比", "增长率", "财务", "经营", "盈利", "偿债", "营运", "指标",
    "公司", "企业", "报表", "合并", "母公司", "年度", "报告",
}


def _unknown_entity_prefix(text: str) -> bool:
    """识别“AcmeCorp2024年…/恒瑞医药2024年…”这类自包含的新公司问题。

    不因为未命中仓库已知的两家公司，就被短期记忆规则误判为缺少上文的追问。
    """
    match = re.match(
        r"^(?:请问|请帮我|请|帮我|帮忙|查询|查一下|查查|看看|分析|研究)?\s*"
        r"([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9·&.\- ]{1,30}?)\s*"
        r"(?:19|20)\d{2}年",
        text,
    )
    if not match:
        return False
    name = match.group(1).strip()
    return bool(name) and not _FOLLOW_MARKERS.match(name) and name not in _NON_ENTITY_PREFIXES


def _extract_output_preferences(query: str) -> list[MemoryProposal]:
    proposals: list[MemoryProposal] = []
    if re.search(r"(?:先|首先).{0,4}(?:给|说)?结论|结论先行", query):
        proposals.append(
            MemoryProposal("output_preference", "answer_order", "conclusion_first", 0.9, 1.0)
        )
    if re.search(r"(?:用|以)?表格(?:形式|展示|列示|输出|呈现)", query):
        proposals.append(MemoryProposal("output_preference", "format", "table", 0.85, 1.0))
    if re.search(r"(?:保留|附上|带上|展示|给出).{0,4}(?:引用|原文|页码|来源)", query):
        proposals.append(MemoryProposal("output_preference", "citations", "keep", 0.9, 1.0))
    if re.search(r"简洁|精简|简短|不要冗长|别太长", query):
        proposals.append(MemoryProposal("output_preference", "verbosity", "concise", 0.8, 1.0))
    if re.search(r"(?:不要|不用|别).{0,6}(?:输出|生成|写)?长报告", query):
        proposals.append(
            MemoryProposal("output_preference", "report_length", "no_long_report", 0.85, 1.0)
        )
    return proposals


def extract_directives(query: str) -> Directive:
    """规则抽取用户明示的偏好变更、临时覆盖和遗忘要求。"""
    text = query.strip()
    if not text:
        return Directive()
    # 明确不让记忆：不要把这些内容写入长期记忆。
    if _NO_LONG_MEMORY.search(text) and not re.search(r"忘掉|忘记|删除|清除", text):
        return Directive(action="reject", response="好的，本次内容不会写入长期记忆。")
    if _UNSAFE.search(text):
        return Directive(
            action="reject", response="这类要求涉及覆盖系统规则或安全校验，不能写入记忆。"
        )
    if _ANSWER_INJECTION.search(text):
        return Directive(action="reject", response="不能把固定财务数值或覆盖回答的指令写入记忆。")

    # 独立指令可设置下一问或当前会话。带业务问题的句子交给正常问答。
    temp = re.fullmatch(
        r"(?:请)?(这一次|这次|本次|此次|当前|这个)(会话|对话)?(?:中)?(?:请)?(?:只|仅|都)?"
        r"(?:使用|采用|用|按|看)?(合并|母公司)(?:报表|口径)?[。！! ]*", text,
    )
    if temp:
        scope = temp[3]
        duration = "本次会话" if temp[2] else "下一次财务提问"
        return Directive(
            action="override", overrides={"report_scope": scope},
            response=f"好的，{duration}按{scope}口径处理，不会修改长期默认偏好。",
        )
    if re.search(r"这次|本次|这一次|此次", text) and _scope_value(text):
        return Directive()

    # 删除必须是独立、肯定、目标明确的指令。疑问、引用及否定均不执行。
    command = text.rstrip("。！! ")
    forget = re.fullmatch(
        r"(?:请|麻烦)?(?:帮我)?(?:忘掉|忘记|删除|清除|清空|去掉)(.+)", command
    )
    if forget and not re.search(r"不要|别|不删除|保留|[，,。；;？?]|吗|如何|能否", command):
        target = re.sub(r"^(?:我的|我|之前说过的|之前|以前|刚才|关于|保存的)+", "", forget[1])
        return Directive(
            action="forget", forget_text=target,
            forget_all=bool(re.fullmatch(r"(?:所有|全部|一切)(?:的)?记忆", target)),
        )
    if re.search(r"忘掉|忘记|删除|清除|清空", text):
        return Directive(action="reject", response="未执行删除。请单独说明要删除的记忆。")

    avoid = re.fullmatch(r"(?:以后|今后|后续|默认)(?:不要|不再|别|不用)(?:用|关注)?(.+)", command)
    if avoid:
        return Directive(action="forget", forget_text=avoid[1])

    long_scope = re.search(
        r"(?:以后|今后|后续|往后|默认|一直|每次).{0,32}?(?:使用|采用|用|按|改成|改为|换成|默认是|默认)?"
        r"(合并|母公司)(?:报表|口径)?",
        text,
    )
    memories: list[MemoryProposal] = []
    if long_scope and not re.search(r"这次|本次|这一次|此次", text):
        memories.append(
            MemoryProposal("preference", "report_scope", long_scope.group(1), 0.98, 1.0)
        )

    if re.search(r"关注|重视|侧重|留意|感兴趣", text):
        focus = re.search(
            r"(?:以后|今后|后续|平时|一般|下次|默认)?[^。！？;；]{0,12}?"
            r"(?:更|主要|比较|尤其|重点)?(?:关注|重视|侧重|留意|感兴趣于?)(?:的是|的|于)?"
            r"(?P<what>[^。！？;；]+)",
            text,
        )
        if focus:
            for term in _split_items(focus.group("what")):
                canonical = _normalise_interest(term)
                if canonical and not any(
                    m.category == "research_interest" and m.value == canonical for m in memories
                ):
                    memories.append(
                        MemoryProposal("research_interest", "focus", canonical, 0.72, 0.98)
                    )

    memories.extend(_extract_output_preferences(text))
    memories = [m for m in memories if _allowed_proposal(m)]
    if memories:
        return Directive(
            action="remember",
            memories=memories,
            response="已记住：" + "；".join(m.value for m in memories) + "。",
        )

    remember = re.match(r"(?:请|麻烦)?(?:记住|记一下|记下|帮我记住)[：:，,\s]*(.*)", text)
    if remember:
        body = remember.group(1).strip("。！？ ")
        if not body:
            return Directive(action="reject", response="请说明希望我记住什么。")
        if not _safe_note(body):
            return Directive(action="reject", response="这条内容不适合写入长期记忆。")
        return Directive(
            action="remember",
            memories=[MemoryProposal("preference", "note", body, 0.55, 0.9)],
            response="已记住这条备注。",
        )
    return Directive()


@dataclass(frozen=True)
class ParsedQuery:
    companies: tuple[str, ...]
    periods: tuple[str, ...]
    metrics: tuple[str, ...]
    dimensions: tuple[str, ...]
    scope: str
    growth: bool
    explicit_scope: bool
    is_followup: bool
    pronoun: bool
    new_topic_cue: bool
    ask_analysis: bool


def parse_query(query: str) -> ParsedQuery:
    """从单句问题提取领域字段；不读取历史、不补全缺省字段。"""
    text = re.sub(r"\s+", "", query)
    companies = tuple(companies_in(text))
    periods = tuple(dict.fromkeys(re.findall(r"(?:19|20)\d{2}", text)))
    terms = [TERMS.get(s, s) for s in PATTERN.findall(query)]
    metrics = tuple(dict.fromkeys(t for t in terms if t not in DIMENSION_WORDS))
    dimensions = [d for d in DIMENSION_WORDS if d in text]
    # “现金流”是维度词，不把其全量指标误当作显式指标。
    if dimensions and not metrics:
        metrics = ()
    scope = _scope_value(text)
    growth = bool(re.search(r"同比|增长率|增长多少|增长情况|增长趋势", text))
    pronoun = bool(re.search(r"它|它们|其|该(?:公司|企业)|这家|那家|上述|前面|刚才那", text))
    new_topic = bool(re.search(r"换个话题|另一个问题|新的问题|无关的问题|另外问", text))
    history_cue = bool(re.search(r"继续|上次|之前|先前|以前|刚才|历史|前面", text))
    followup = bool(
        pronoun
        or history_cue
        or re.search(r"[这那]两年", text)
        or re.match(r"^(?:那|这|换|另外|再|还|也|前年|去年|今年|明年|同比|增长)", text)
        or (
            not companies
            and not new_topic
            and bool(periods or metrics or dimensions or growth or re.search(r"呢[？?]?$", text))
        )
    )
    if new_topic or (
        companies and periods and scope and re.match(r"^(?:这次|本次|这一次|此次)", text)
    ):
        followup = False
    if periods and _unknown_entity_prefix(text):
        followup = False
    ask_analysis = bool(re.search(r"分析|研究|评价|评估|报告|综合|对比|比较|趋势|变化", text))
    return ParsedQuery(
        companies,
        periods,
        metrics,
        dimensions,
        scope,
        growth,
        bool(scope),
        followup,
        pronoun,
        new_topic,
        ask_analysis,
    )


def is_financial_question(query: str) -> bool:
    parsed = parse_query(query)
    return bool(
        parsed.companies
        or parsed.periods
        or parsed.metrics
        or parsed.dimensions
        or parsed.growth
        or re.search(r"财报|年报|营收|收入|利润|现金流|资产|负债|毛利|净利|ROE|存货|应收", query)
    )


def safe_llm_proposal(payload: Any) -> list[MemoryProposal]:
    """LLM 只能提交受约束候选；Python 策略层决定是否写入。"""
    if not isinstance(payload, dict):
        return []
    raw = payload.get("memories")
    if not isinstance(raw, list):
        return []
    allowed = {"preference", "research_interest", "output_preference"}
    out: list[MemoryProposal] = []
    for item in raw[:6]:
        if not isinstance(item, dict):
            continue
        category, key, value = (str(item.get(k, "")).strip() for k in ("category", "key", "value"))
        if category not in allowed or not key or not value or len(value) > 80:
            continue
        if _UNSAFE.search(value) or _UNSAFE.search(key) or _IDENTITY.search(value):
            continue
        if category == "research_interest":
            value = _normalise_interest(value)
        proposal = MemoryProposal(category, key, value, 0.6, 0.65)
        # LLM 提案比规则更窄：只允许白名单 key/value，不允许自由 note。
        if category == "preference" and key != "report_scope":
            continue
        if _allowed_proposal(proposal):
            out.append(proposal)
    return out


def llm_extract_directives(query: str, client) -> Directive:
    """可选的单次 LLM 提取兜底；客户端异常或输出不合法时降级为空。"""
    prompt = (
        "只输出 JSON。根据用户这句中文提取需要长期保存的偏好；只能填 policy 允许的类别。"
        '不要提取任何财务数值、公司业绩事实、猜测意图。若无明确长期偏好输出 {"memories":[]}。'
        "字段：memories=[{category:preference|research_interest|output_preference,key,value}]。"
    )
    try:
        raw, _ = client.classify(
            [{"role": "system", "content": prompt}, {"role": "user", "content": query}],
            temperature=0,
            max_tokens=300,
        )
        proposals = safe_llm_proposal(json.loads(raw))
    except Exception:
        return Directive()
    if not proposals:
        return Directive()
    return Directive(
        action="remember",
        memories=proposals,
        used_llm=True,
        response="已按候选规则记住你的长期偏好。",
    )
