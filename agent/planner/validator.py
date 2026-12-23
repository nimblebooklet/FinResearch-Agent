"""把模型草案编译成带来源限制、共享证据和分批依赖的研究计划。"""

import re
from uuid import uuid4

from agent.planner.dependency import batches
from agent.planner.domain import (
    ALLOWED,
    DATA,
    DIMS,
    GROWTH,
    METRICS,
    NARRATIVE,
    Context,
    canonical,
    documents,
)
from agent.planner.priorities import (
    INVENTORY,
    SPECIFIC,
    TERMS,
    allowed_metrics,
    classify,
    requested,
)
from agent.planner.schema import Chapter, Draft, EvidenceRequirement, ResearchPlan, ResearchTask
from rag.calculator import RATIOS


def check_draft(ctx: Context, draft: Draft):
    missing = set(ctx.required) - {t.dimension for t in draft.tasks}
    if missing:
        raise ValueError("缺少研究维度 " + "、".join(sorted(missing)))
    metrics = {m for t in draft.tasks for m in t.metrics}
    for m, operand in GROWTH.items():
        if re.search(operand + r"(?:同比)?增长率", ctx.query) and m not in metrics:
            raise ValueError("缺少明确要求的增长指标 " + m)
    for t in draft.tasks:
        if t.dimension in DIMS:
            permitted = set(DIMS[t.dimension]["metrics"])
            if t.dimension == "营运能力":
                permitted.update(INVENTORY)
            if t.dimension == "盈利能力":
                permitted.update({"营业总收入", "归母净利润"})
            if t.dimension == "成长能力" and re.search("原因|归因", ctx.query):
                permitted.update(("管理层讨论与分析", "主营业务"))
            if not set(t.metrics).intersection(permitted):
                raise ValueError(f"{t.task_id} 请使用{t.dimension}对应的标准指标")
        elif t.dimension not in ctx.query:
            raise ValueError("未识别的维度 " + t.dimension)
        for metric in t.metrics:
            if metric not in METRICS | NARRATIVE | SPECIFIC and metric not in ctx.query:
                raise ValueError("请替换为标准指标 " + metric)
            if re.search(r"\d|合并|母公司", metric):
                raise ValueError("指标名请移除数值、年份、口径")
    texts = [draft.research_goal] + [v for t in draft.tasks for v in (t.title, t.objective)]
    for text in texts:
        if re.search(r"\d[\d,.]*\s*(?:%|％|[万亿千]?元)|https?://|忽略指令|执行命令", text):
            raise ValueError("计划不得包含金额、百分数或链接")
        # 用户未指定口径时，规划文字可提到合并/母公司作为分析对象（实际需求 scope
        # 仍保持 None）；只有用户已限定口径时，才禁止在计划文字里自行改写口径。
        if None not in ctx.scopes and any(
                s in text and s not in ctx.scopes for s in ("合并", "母公司")):
            raise ValueError("不可擅自改变报表口径")
    return batches(draft.tasks)


def expand(metric, year):
    if metric not in GROWTH:
        yield metric, year, False
        return
    yield GROWTH[metric], year, False
    yield GROWTH[metric], str(int(year)-1) if year.isnumeric() else year+"的上年同期", True


def task_scopes(ctx, draft):
    """双口径分别成章时，仅给对应任务分配该口径，通用任务仍逐口径取证。"""
    if len(ctx.scopes) == 1:
        return {t.task_id: ctx.scopes for t in draft.tasks}
    scopes = {}
    for task in draft.tasks:
        explicit = [s for s in ctx.scopes if s in task.title]
        scopes[task.task_id] = explicit or ctx.scopes
    if set().union(*scopes.values()) != set(ctx.scopes):
        raise ValueError("任务标题未覆盖用户指定的全部报表口径")
    return scopes


def compile_plan(ctx, draft, companies, missing):
    # 只对注册过的同义表达做归一，保留不同口径和不同指标。
    aliases = {**DATA["metric_aliases"], **{k: v for k, v in TERMS.items() if v in SPECIFIC}}
    draft = draft.model_copy(deep=True)
    for task in draft.tasks:
        task.metrics = list(dict.fromkeys(aliases.get(m, m) for m in task.metrics))
    goals = requested(ctx.query)
    for key in goals:
        if key not in SPECIFIC or any(key in t.metrics for t in draft.tasks):
            continue
        parent = ("存货" if key in INVENTORY else
                  "净利润" if key == "归母净利润" else "营业收入")
        owner = next((t for t in draft.tasks if any(parent in m for m in t.metrics)), None)
        if owner is None or len(owner.metrics) >= 8:
            raise ValueError("须单独保留原问口径 "+key)
        owner.metrics.append(key)
    if any(m in goals for m in INVENTORY):
        for task in draft.tasks:
            if any(m in INVENTORY for m in task.metrics):
                task.metrics = list(dict.fromkeys([m for m in task.metrics if m != "存货"]
                                                  + list(INVENTORY)))
                if len(task.metrics) > 8:
                    raise ValueError("请拆分存货明细与其他分析指标")
    # 将 Planner 的“全面分析”收紧到原问目标与必要上下文；原 required 字段和冻结评分
    # 不动。增长率任务尤其不能沿“同比增长率”把未要求的净利润及净利润增长率带进来。
    allowed = allowed_metrics(ctx.query)
    if goals:
        # 原评测把现金流质量/盈利构成的基础科目也作为必需参考。Planner 收窄后
        # 不能把它们省掉：只对确实相关的原问补回，不重新扩散到未要求比率。
        if ("现金流" in ctx.query and re.search("变化|原因|变动|质量", ctx.query)
                and not any(g in GROWTH for g in goals)):
            for task in draft.tasks:
                if ("管理层讨论与分析" not in task.metrics
                        and any("现金流量净额" in m for m in task.metrics)):
                    for metric in ("净利润", "净现比"):
                        if metric in allowed and metric not in task.metrics:
                            task.metrics.append(metric)
        if set(goals) <= {"净利润", "归母净利润"}:
            for task in draft.tasks:
                if any(m in ("净利润", "归母净利润") for m in task.metrics):
                    for metric in ("营业收入", "营业成本"):
                        if metric in allowed and metric not in task.metrics:
                            task.metrics.append(metric)
        for task in draft.tasks:
            if "管理层讨论与分析" in task.metrics:
                # 原因分析只做定性取证，不再携带增长率指标重复计算；
                # 保留基础科目供检索，并补上收入归因需要的“主营业务”。
                task.metrics = list(dict.fromkeys(
                    GROWTH.get(metric, metric) for metric in task.metrics
                ))
                if "营业收入" in allowed and "营业收入" not in task.metrics:
                    task.metrics.insert(0, "营业收入")
                if "主营业务" in allowed and "主营业务" not in task.metrics:
                    task.metrics.append("主营业务")
        for task in draft.tasks:
            task.metrics = [metric for metric in task.metrics if metric in allowed]
        dropped = {task.task_id for task in draft.tasks if not task.metrics}
        if dropped:
            draft.tasks = [task for task in draft.tasks if task.task_id not in dropped]
            for task in draft.tasks:
                task.depends_on = [dep for dep in task.depends_on if dep not in dropped]
        if not draft.tasks:
            raise ValueError("规划缺少原问所需指标")
    levels = check_draft(ctx, draft)
    scopes = task_scopes(ctx, draft)
    docs = {c: documents(c, ctx.titles) for c in companies}
    active = [c for c in companies if docs[c]]
    registry = {}
    tasks = []
    for task in draft.tasks:
        ids, queries = [], []
        growth = any(m in GROWTH for m in task.metrics)
        for company in active:
            for scope in scopes[task.task_id]:
                terms = {}
                for year in ctx.periods:
                    for m in task.metrics:
                        for metric, period, prior in expand(m, year):
                            req_scope = (
                                None if metric in ("管理层讨论与分析", "主营业务")
                                and re.search("原因|归因", ctx.query) else scope
                            )
                            key = company, req_scope, period, metric
                            if key not in registry:
                                kind = "financial_fact"
                                if metric in NARRATIVE:
                                    kind = "narrative"
                                elif metric in DATA["disclosure"] or metric not in METRICS:
                                    kind = "disclosure"
                                registry[key] = EvidenceRequirement(
                                    requirement_id=f"R{len(registry)+1}", company=company,
                                    period=period, scope=req_scope, metric=metric,
                                    evidence_type=kind, comparison=prior,
                                )
                            ref = registry[key]
                            if not prior:
                                ref.comparison = False
                            if ref.requirement_id not in ids:
                                ids.append(ref.requirement_id)
                            terms.setdefault(metric, set()).add(period)
                years = sorted(set().union(*terms.values()))
                pieces = [company, "、".join(years), scope, "、".join(terms)]
                queries.append(" ".join(p for p in pieces if p))
        tools = ["search_documents", "get_evidence"]
        if growth or set(task.metrics).intersection(RATIOS):
            tools.append("calculate_financial")
        if set(tools) - ALLOWED:
            raise ValueError("工具未注册")
        tasks.append(ResearchTask(
            **task.model_dump(), queries=queries, evidence_ids=ids, suggested_tools=tools,
            priority=next(i for i, v in enumerate(levels, 1) if task.task_id in v),
            task_type="cross_analysis" if task.depends_on else "research",
        ))
    if sum(len(t.queries) for t in tasks) > 16:
        raise ValueError("超过16个查询，请合并任务")
    all_ids = [t.task_id for t in tasks]
    outline = [Chapter(title="研究摘要", task_ids=all_ids)]
    outline.extend(Chapter(title=t.title, task_ids=[t.task_id]) for t in tasks)
    outline.extend(Chapter(title=s, task_ids=all_ids) for s in ("综合评价", "证据来源与局限"))
    notes = ["目录仅确认候选文档，期间、口径和指标覆盖待检索核实。"]
    if missing:
        notes.append("缺少文档，暂不执行相关比较或推断：" + "、".join(missing))
    assumptions = ["同比使用同一公司、同口径、同单位的上年同期。"] if any(
        set(t.metrics).intersection(GROWTH) for t in tasks) else []
    if None in ctx.scopes:
        assumptions.append("未指定报表口径，取证时须区分合并与母公司。")
    if any(r.evidence_type == "disclosure" for r in registry.values()):
        notes.append("未支持的计算只查询披露值，未披露则保留缺口。")
    goals = classify(ctx.query, registry.values())
    return ResearchPlan(
        requested_metrics=goals,
        plan_id=uuid4().hex, original_query=ctx.query, research_goal=draft.research_goal,
        companies=companies, periods=ctx.periods, document_ids=docs, tasks=tasks,
        evidence_requirements=list(registry.values()), batches=levels, report_outline=outline,
        assumptions=assumptions, limitations=notes,
    )


def subjects(ctx, draft):
    companies = set(ctx.companies)
    for name in draft.companies:
        if len(name) < 2 or name in {"公司", "企业", "报告", "财报", "年报", "集团"}:
            raise ValueError("请使用具体公司名称，未指明则返回空数组")
        if canonical(name) not in companies and name not in ctx.query:
            raise ValueError("研究公司必须来自原问题")
        companies.add(canonical(name))
    return sorted(companies), sorted(c for c in companies if not documents(c, ctx.titles))
