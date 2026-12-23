"""对每个子任务隔离模型消息、证据编号及用量。"""

from copy import copy
from dataclasses import replace
from itertools import zip_longest
from time import monotonic

from langgraph.graph import END, START, StateGraph

from agent.evidence.checker import audit
from agent.evidence.matcher import attach_period, period_index
from agent.evidence.recovery import calculations, recover, supplement
from agent.evidence.strategy import risk_passages, statement_index
from agent.executor.budget import StopWork
from agent.executor.schema import TaskResult
from agent.executor.scope import guard, label, scope_of, title_index
from agent.planner.domain import GROWTH
from agent.planner.priorities import INVENTORY, SPECIFIC
from agent.router.schema import RouteDecision
from graph.deps import Dependencies
from graph.nodes.dispatch import rag
from graph.nodes.react import after_step, plan, tools
from graph.nodes.verify import verify
from graph.state import AgentState
from llm.client import ChatClient
from rag.compressor import CompressedContext
from rag.pipeline import PipelineError, RAGPipeline
from rag.result import RAGTrace
from rag.router import Task


class WorkerChat:
    """按任务计量，复用原有 JSON 解析和引用校验。"""

    def __init__(self, client, meter):
        self.client, self.meter = client, meter

    def request(self, action, messages, **kwargs):
        self.meter.reserve(action, calls=1)
        tokens = None
        try:
            if not isinstance(self.client, ChatClient):
                return getattr(self.client, action)(messages, **kwargs)
            client = copy(self.client)
            client.timeout = max(0.1, min(client.timeout, self.meter.deadline-monotonic()))
            client.max_retries = 1
            if action == "chat_tools":
                reply, usage = client.research_tools(messages, kwargs["tools"])
                tokens = usage.get("total_tokens")
            else:
                info = {}
                reply = client.generate_text(messages, direct=True, stats=info, **kwargs)
                if all(info.get(k) is not None for k in ("prompt_tokens", "completion_tokens")):
                    tokens = info["prompt_tokens"] + info["completion_tokens"]
                self.meter.events.append("finish:" + str(info.get("finish_reason")))
            self.meter.check()
            return reply
        finally:
            self.meter.account(tokens=tokens)

    def chat(self, messages, **kwargs):
        return self.request("chat", messages, **kwargs)

    def chat_tools(self, messages, tools):
        return self.request("chat_tools", messages, tools=tools)


class WorkerPipeline(RAGPipeline):
    def __init__(self, base, pool, meter, titles, periods=None):
        super().__init__(base.searcher, base.compressor, WorkerChat(base.client, meter), k=base.k)
        self.base, self.pool, self.meter = base, pool, meter
        self.titles = titles
        self.periods = periods or {}

    def retrieve(self, query, *, doc_id=None, task="auto", hint=""):
        if not doc_id:
            raise ValueError("必须限定文档")
        ctx, trace = self.pool.get(
            (doc_id, query, task, hint, self.k),
            lambda: self.base.retrieve(query, doc_id=doc_id, task=task, hint=hint),
            self.meter,
        )
        if any(e.doc_id != doc_id or any(s.doc_id != doc_id for s in e.spans)
               for e in ctx.evidences):
            raise ValueError("检索结果超出文档范围")
        refs = [attach_period(label(e, self.titles), self.periods) for e in ctx.evidences]
        wanted = {s for s in ("合并", "母公司") if s in query}
        # 管理层讨论/主营业务原文通常不写报表口径，不能按口径词直接删掉。
        narrative_query = any(t in query for t in ("管理层讨论与分析", "主营业务"))
        if wanted and not narrative_query:
            refs = [e for e in refs if scope_of(e) == wanted]
        return replace(ctx, evidences=tuple(refs), context_text="\n".join(
            e.text for e in refs)), trace


def calculation(pipe, query, doc_id):
    """复用 ReAct 节点，不再经过 Supervisor 或研究规划。"""
    deps = Dependencies(lambda: pipe.client, lambda: pipe)

    def act(state):
        pipe.meter.reserve(state["pending"]["name"], tools=1)
        return tools(state, deps)

    def finish(state):
        if "context" not in state:
            pipe.meter.reserve("search_documents", tools=1)
        pipe.meter.reserve("calculate_financial", tools=1)
        return rag(state, deps)

    graph = StateGraph(AgentState)
    graph.add_node("plan", lambda s: plan(s, deps))
    graph.add_node("tools", act)
    graph.add_node("rag", finish)
    graph.add_node("verify", lambda s: verify(s, deps))
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_step, ["tools", "rag"])
    graph.add_conditional_edges("tools", after_step, ["plan", "rag", "verify"])
    graph.add_edge("rag", "verify")
    graph.add_edge("verify", END)
    state = graph.compile().invoke({
        "query": query, "doc_id": doc_id, "task": "calculation",
        "decision": RouteDecision("calculation", "rule", "fast", "research"),
    })
    if not state["verified"]:
        raise ValueError("计算校验失败")
    requested = {s for s in ("合并", "母公司") if s in query}
    return guard(state["rag"], state["context"], requested)


def merge_context(query, sources, *, protected_spans=()):
    # 轮流取各来源的证据，避免单一文档占满上下文；已验证证据先固定保留。
    selected, seen, tokens = [], set(), 0
    dropped = False
    protected_spans = set(protected_spans)

    def add(ref, *, protected=False):
        nonlocal dropped, tokens
        if ref is None or ref.spans in seen:
            return
        if not protected and tokens + ref.token_count > 3000:
            dropped = True
            return
        seen.add(ref.spans)
        tokens += ref.token_count
        eid = f"E{len(selected)+1}"
        text = ref.text.replace(f"[{ref.evidence_id}]", f"[{eid}]", 1)
        selected.append(replace(ref, evidence_id=eid, text=text))

    if protected_spans:
        for group in zip_longest(*sources):
            for ref in group:
                if ref is not None and ref.spans in protected_spans:
                    add(ref, protected=True)
        for group in zip_longest(*sources):
            for ref in group:
                add(ref)
    else:
        for group in zip_longest(*sources):
            for ref in group:
                add(ref)
    text = "\n".join(e.text for e in selected)
    return CompressedContext(query, tuple(selected), text, tokens, tokens, 1., "sum", dropped)


def dependency_inputs(parent, required, inherited):
    """按需求编号和结果分片绑定前驱引文，避免把不相关的缺口带给下游。"""
    shared = required.intersection(inherited)
    inputs = {}
    for f in parent.findings:
        if f.requirement_id not in shared or f.status != "satisfied" or not f.evidence_ids:
            continue
        part = parent.parts[f.part]
        refs = {e.evidence_id: e for e in part.citations}
        if set(f.evidence_ids) <= refs.keys():
            inputs[f.requirement_id] = [refs[k] for k in f.evidence_ids]
    trace = dict(required=sorted(shared), received=sorted(inputs),
                 unresolved=sorted(shared-inputs.keys()), parent_status=parent.status)
    return trace, list(dict.fromkeys(e for group in inputs.values() for e in group))


def completion_status(*, blocking_gaps, cited, docs, missing_documents):
    """子任务是否完成只由阻塞项决定；可选扩展或回答语气不再降级。"""
    if not cited:
        return "insufficient"
    if blocking_gaps or missing_documents or cited != docs:
        return "partial"
    return "completed"


def analysis(pipe, task, groups, parents, requirements, plan, record, reqs, index):
    sources = []
    for _, doc in groups:
        focused = []
        for req in reqs:
            if req.metric not in SPECIFIC or doc not in plan.document_ids[req.company]:
                continue
            for ref in index.get((doc, req.metric), ()):
                if req.scope and not ref.spans[0].text.startswith(req.scope):
                    continue
                if req.metric in INVENTORY and req.period not in ref.text+ref.doc_title:
                    if req.period != "报告期" and "期初余额" not in ref.text:
                        continue
                if ref not in focused:
                    focused.append(ref)
        if focused:
            sources.append(focused)
    new_ids = set(task.evidence_ids)
    required = {r.requirement_id for r in reqs if r.required}
    for parent in parents:
        trace, refs = dependency_inputs(parent, required, requirements[parent.task_id])
        record.dependencies[parent.task_id] = trace
        new_ids.difference_update(trace["received"])
        if not refs:
            continue
        sources.append(refs)
        pipe.meter.account(reused=len(refs))
    if not parents or new_ids:
        for query, doc in groups:
            pipe.meter.reserve("search_documents", tools=1)
            context, _ = pipe.retrieve(query, doc_id=doc, task="analysis")
            sources.append(context.evidences)
    query = (f"{task.title}。{task.objective}。范围：{'；'.join(q for q, _ in groups)}。"
             "只回答本子问题，分别写明主体、年份。严格按各自原文表题区分母公司与合并口径，"
             "未标明时保留未知，不推断口径。缺少可比证据时说明，不混算。"
             "每条陈述绑定对应证据，逐项核实目标指标。禁止自行推算比率，缺少披露值时由程序另算。")
    ctx = merge_context(query, sources)
    ctx = recover(pipe, task, plan, record, reqs, ctx, index, merge_context)
    required = "、".join(dict.fromkeys(r.metric for r in reqs if r.required))
    query += (f"用户问题为“{plan.original_query}”。本子任务须覆盖{required}及任务目标。"
              "不扩展到未要求的同行、预测或额外口径。缺失必需项必须明确列出。"
              "经营风险与应对须逐项区分，排除审计程序和标为不适用的项目。")
    derived = calculations(record, reqs, plan, ctx, pipe.meter)
    if derived:
        computed = "、".join(f"{p.calculation.scope}{p.generated.operands[0].period}年"
                            f"{p.calculation.operation}" for p in derived)
        query += (f"计算器已独立完成{computed}。本次只核对其操作数及其他任务，"
                  "无需回答已计算的比率，也不要将其列入缺口。")
    # 将文档名称作为元数据传入，禁止模型自行将证据归给另一公司。
    names = "、".join(f"{e.evidence_id}来自{e.doc_title}" for e in ctx.evidences)
    query += "证据来源：" + names
    ctx = replace(ctx, query=query)
    result = pipe.answer_context(ctx, RAGTrace(task=Task.ANALYSIS))
    state = dict(query=query, doc_id=None, rag=result, context=ctx,
                 decision=RouteDecision("analysis", "rule", "fast", "research"))
    deps = Dependencies(lambda: pipe.client, lambda: pipe)
    if not verify(state, deps)["verified"]:
        raise ValueError("原文校验失败")
    record.parts.insert(0, guard(result, ctx, {
        s for s in ("合并", "母公司") if any(s in q for q, _ in groups)}))
    supplement(record, reqs, plan, ctx, derived)
    if derived:
        record.recovery["calculated"] = [
            {"metric": d.query, "period": d.generated.operands[0].period,
             "scope": d.calculation.scope} for d in derived]
    state["rag"] = record.parts[0]
    if not verify(state, deps)["verified"]:
        record.parts.clear()
        raise ValueError("新增引用原文校验失败")


def make_worker(plan_data, base, pool):
    index = statement_index(base.searcher.retriever.by_id.values())
    if any(r.metric in ("风险因素", "应对措施") for r in plan_data.evidence_requirements):
        for doc, refs in risk_passages(base.searcher.retriever.by_id.values()).items():
            index[doc, "风险段落"] = refs
    titles = title_index(item.chunk for item in base.searcher.retriever.by_id.values())
    periods = period_index(base.searcher.retriever.by_id.values())
    requirements = {t.task_id: t.evidence_ids for t in plan_data.tasks}
    by_id = {r.requirement_id: r for r in plan_data.evidence_requirements}
    missing = [c for c, ids in plan_data.document_ids.items() if not ids]

    def run(task, parents, meter):
        pipe = WorkerPipeline(base, pool, meter, titles, periods)
        if missing and parents:
            return TaskResult(task.task_id, "blocked", notes=["缺少材料 " + "、".join(missing)])
        groups = []
        for query in task.queries:
            company = next((c for c in plan_data.companies if query.startswith(c + " ")), "")
            docs = plan_data.document_ids.get(company, [])
            if len(docs) != 1:
                return TaskResult(task.task_id, "blocked", notes=["需要明确唯一文档"])
            groups.append((query, docs[0]))
        if not groups or len(groups) > 2:
            return TaskResult(task.task_id, "blocked", notes=["超出单任务两次检索范围"])
        scopes = {by_id[i].scope for i in task.evidence_ids}
        compatible = [p for p in parents if {by_id[i].scope for i in requirements[p.task_id]}
                      <= scopes and all(part.status in ("partial", "answered") for part in p.parts)]
        if parents and len(compatible) != len(parents):
            return TaskResult(task.task_id, "blocked", notes=["前置任务存在口径歧义或冲突"])
        growth = [GROWTH[m] for m in task.metrics if m in GROWTH]
        growth_base = {GROWTH[m] for m in task.metrics if m in GROWTH}
        years = plan_data.periods
        pure_growth = bool(growth) and set(task.metrics) <= set(GROWTH) | growth_base
        calculate = pure_growth and len(years) == 1 and years[0].isnumeric() and len(groups) == 1
        mode = "react" if calculate else "synthesis" if compatible else "direct"
        result = TaskResult(task.task_id, "completed", mode)
        reqs = [by_id[i] for i in task.evidence_ids]
        if missing:
            result.notes.append("仅有部分公司材料")
        try:
            if calculate:
                year = int(years[0])
                company = groups[0][0].split()[0]
                for metric in growth:
                    query = (f"{company}{year}年{next(iter(scopes)) or ''}{metric}"
                             f"较{year-1}年同比增长率是多少？")
                    result.parts.append(calculation(pipe, query, groups[0][1]))
                if set(task.metrics) - set(growth) - set(GROWTH) - growth_base:
                    result.notes.append("本次计算仅覆盖增长率及对应原始值")
            else:
                if missing:
                    task = task.model_copy(update={
                        "title": task.dimension,
                        "objective": "仅列出有文档的企业资料，不进行跨公司比较。",
                    })
                analysis(pipe, task, groups, compatible, requirements,
                         plan_data, result, reqs, index)
                if growth:
                    result.notes.append("跨期间或跨口径计算待逐项核实")
        except (StopWork, PipelineError, ValueError) as exc:
            if not result.parts:
                raise
            result.notes.append(type(exc).__name__)
        docs = {doc for _, doc in groups}
        for p in result.parts:
            for e in p.citations:
                for span in e.spans:
                    c = base.searcher.retriever.by_id[span.chunk_id].chunk
                    if (not c.start <= span.start < span.end <= c.end
                            or span.doc_id != c.doc_id or e.doc_id != c.doc_id
                            or c.page != span.page
                            or c.text[span.start-c.start:span.end-c.start] != span.text):
                        raise ValueError("补充证据原文校验失败")
        result.findings = audit(reqs, result.parts, plan_data.document_ids,
                                plan_data.original_query)
        blocking_gaps = [r.metric for r, f in zip(reqs, result.findings, strict=True)
                         if getattr(r, "priority", "required") != "optional"
                         and f.status != "satisfied"]
        if blocking_gaps:
            result.notes.append("未核实的必需证据 "
                                + "、".join(dict.fromkeys(blocking_gaps)))
        cited = {e.doc_id for p in result.parts for e in p.citations}
        if not cited <= docs:
            raise ValueError("跨文档证据")
        if cited != docs:
            result.notes.append("部分目标文档缺少有效引用")
        result.status = completion_status(
            blocking_gaps=blocking_gaps, cited=cited, docs=docs,
            missing_documents=missing,
        )
        return result
    return run
