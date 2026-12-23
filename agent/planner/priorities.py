"""按用户原问识别交付项。保留 required 字段给既有任务验收。"""
import re

from agent.planner.domain import DATA, DIMS, GROWTH, METRICS, NARRATIVE
from rag.calculator import RATIOS

INVENTORY = ("存货账面余额", "存货跌价准备", "存货账面净值")
SPECIFIC = {"归母净利润", "营业总收入", *INVENTORY}
TERMS = {**DATA["metric_aliases"], "存货余额": INVENTORY[0], "存货净值": INVENTORY[2],
         "存货账面价值": INVENTORY[2], "归属于母公司股东的净利润": "归母净利润",
         "归属于上市公司股东的净利润": "归母净利润", "经营现金流量": "经营活动现金流量净额",
         "经营现金流": "经营活动现金流量净额", "营收": "营业收入",
         "利润增长": "净利润增长率"}
NAMES = METRICS | NARRATIVE | SPECIFIC | set(TERMS)
PATTERN = re.compile("|".join(map(re.escape, sorted(NAMES, key=lambda s: (-len(s), s)))))


def requested(query):
    terms = list(dict.fromkeys(TERMS.get(s, s) for s in PATTERN.findall(query)))
    if re.search("原因|归因|为什么|为何", query):
        terms.append("管理层讨论与分析")
        if "营业收入" in query:
            terms.append("主营业务")
    if re.search("经营风险|风险因素", query):
        terms.extend(["风险因素", "应对措施"])
    explicit = set(terms)
    for name, info in DIMS.items():
        if name not in query:
            continue
        specific = set(info["metrics"]) | (SPECIFIC if name == "盈利能力" else set())
        if not specific.intersection(explicit):
            terms.extend(info["metrics"])
    return list(dict.fromkeys(terms))


def allowed_metrics(query):
    """本轮进入执行计划的指标：用户目标、必要依赖及既有分析上下文。

    只按原问和必要上下文收紧范围；不删除用户明确要求的指标，
    也不把毛利率、净利率、净资产收益率等未点名的比率一律强塞给 Planner。
    """
    goals = requested(query)
    allowed = set(goals)
    for goal in goals:
        allowed.update(RATIOS.get(goal, ()))
        if goal in GROWTH:
            allowed.add(GROWTH[goal])
    # 现金流质量分析需要净利润和净现比；这是原评测与业务分析的必要上下文。
    if "现金流" in query:
        allowed.update(("净利润", "净现比"))
    # 点名净利润时保留收入、成本作为利润构成的分析基础，但不扩展到未要求比率。
    if any(goal in ("净利润", "归母净利润") for goal in goals):
        allowed.update(("营业收入", "营业成本"))
    if any(metric in INVENTORY for metric in goals):
        allowed.update(INVENTORY)
    return allowed


def classify(query, requirements):
    goals = requested(query)
    dependencies = {m for key in goals for m in RATIOS.get(key, ())}
    dependencies.update(GROWTH[key] for key in goals if key in GROWTH)
    if re.search("计算|复算|推算", query):
        for ratio, operands in (("存货周转率", ("存货", "营业成本")),
                                ("应收账款周转率", ("应收账款", "营业收入"))):
            if ratio in goals:
                dependencies.update(operands)
    for req in requirements:
        if req.metric in goals or not goals:
            req.priority = "required"
        elif req.metric in dependencies or req.comparison:
            req.priority = "supporting"
        else:
            req.priority = "optional"
    return goals
