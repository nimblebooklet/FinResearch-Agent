"""真实图与规划器，模型只使用本地模拟。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import main
from agent.planner.domain import Context
from agent.planner.planner import Planner
from agent.planner.schema import Draft
from agent.planner.validator import compile_plan
from agent.router.rules import rules
from agent.router.schema import RouterInput
from config.settings import Settings
from graph.builder import SingleAgent
from graph.deps import Dependencies
from rag.compressor import ExtractiveCompressor
from rag.pipeline import PipelineError
from rag.result import RAGTrace
from rag.retriever import IndexedChunk
from rag.schema import Chunk, Hit, make_chunk_id

QUERY = "综合分析贵州茅台2024年合并净利润增长率与现金流"
DOCS = {"a": "贵州茅台2024年度报告", "b": "中芯招股书"}


def task(number, *deps):
    return {"task_id": f"T{number}", "title": "增长研究", "objective": "核查同比",
            "dimension": "成长能力", "metrics": ["净利润增长率"],
            "depends_on": [f"T{n}" for n in deps]}


def draft():
    return {
        "research_goal": "研究利润和现金流", "companies": ["贵州茅台"],
        "tasks": [task(1), {**task(2, 1), "title": "交叉分析", "dimension": "现金流",
                            "metrics": ["净利润", "经营活动现金流量净额"]}],
    }


def services(*responses):
    model = Mock()
    model.classify.side_effect = [
        v if isinstance(v, Exception) else (json.dumps(v), {"total_tokens": 7})
        for v in responses
    ]
    return Dependencies(Mock(), Mock(), planner=lambda: Planner(model, DOCS))


def only(*responses, query=QUERY, doc_id=None):
    deps = services(*responses)
    got = SingleAgent(deps).ask(query, plan_only=True, doc_id=doc_id)
    deps.pipeline.assert_not_called()
    deps.chat.assert_not_called()
    assert got.trace["path"] == ["supervisor", "research_plan", "verify"]
    return got


def test_plan_only_cli(monkeypatch, capsys):
    agent = SingleAgent(services(draft()))
    monkeypatch.setattr(SingleAgent, "from_settings", lambda _: agent)
    assert main.main(["agent", QUERY, "--plan-only", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["status"] == "planned" and got["trace"]["planner"]["tokens"] == 7
    assert got["trace"]["execution_backend"] == "planner"
    assert not got["citations"] and not got["research_plan"]["executed"]


def test_growth_dedup_and_outline():
    got = only(draft())
    assert got.status == "planned" and got.verified
    plan = got.planning.plan
    assert plan.batches == [["T1"], ["T2"]]
    assert plan.document_ids == {"贵州茅台": ["a"]}
    assert plan.tasks[0].evidence_ids[0] == plan.tasks[1].evidence_ids[0]
    assert len(plan.evidence_requirements) == 3
    assert all(r.scope == "合并" for r in plan.evidence_requirements)
    assert plan.evidence_requirements[1].period == "2023"
    assert plan.evidence_requirements[1].comparison
    assert all(c.task_ids and set(c.task_ids) <= {"T1", "T2"} for c in plan.report_outline)


def test_split_scope_and_range():
    plan = only(draft(), query="贵州茅台2023至2024年母公司和合并净利润增长率").planning.plan
    assert len(plan.tasks[0].queries) == 2
    assert {r.scope for r in plan.evidence_requirements} == {"合并", "母公司"}
    # 增长率任务之外，Planner 额外塞进的经营现金流已被范围守卫移除，只保留原问净利润。
    assert plan.tasks[1].metrics == ["净利润"]
    assert len(plan.evidence_requirements) == 6


def test_chapter_scope_isolation():
    d = draft()
    for scope, t in zip(("母公司", "合并"), d["tasks"], strict=True):
        t.update(title=scope+"利润增长分析", dimension="成长能力", metrics=["净利润增长率"])
    plan = only(d, query="贵州茅台2024年母公司和合并净利润增长率").planning.plan
    assert len(plan.tasks[0].queries) == len(plan.tasks[1].queries) == 1
    assert "合并" not in plan.tasks[0].queries[0]
    assert "母公司" not in plan.tasks[1].queries[0]
    assert not set(plan.tasks[0].evidence_ids).intersection(plan.tasks[1].evidence_ids)


def test_unscoped_draft_may_mention_scopes_without_imposing_one():
    query = "从盈利能力、经营风险和经营战略三个方面分析茅台2024年经营情况"
    ctx = Context(query, DOCS, ["贵州茅台"], ["2024"], [None], [])
    draft = Draft.model_validate({
        "research_goal": "分析合并与母公司口径的盈利能力、经营风险和经营战略",
        "companies": ["贵州茅台"],
        "tasks": [{
            "task_id": "T1", "title": "盈利水平", "objective": "说明合并与母公司口径的盈利表现",
            "dimension": "盈利能力", "metrics": ["净利润"], "depends_on": []}]})
    plan = compile_plan(ctx, draft, ["贵州茅台"], [])
    assert plan.tasks and all(r.scope is None for r in plan.evidence_requirements)


@pytest.mark.parametrize("fault", ["cycle", "self", "missing", "depth", "duplicate",
                                   "tool", "scope", "company", "dimension", "amount", "count"])
def test_invalid_plan_never_accepted(fault):
    d = draft()
    tasks = d["tasks"]
    if fault == "tool":
        tasks[0]["suggested_tools"] = ["shell"]
    elif fault == "scope":
        tasks[0]["title"] = "母公司净利润分析"
    elif fault == "company":
        d["companies"].append("中芯国际")
    elif fault == "dimension":
        tasks.pop()
    elif fault == "amount":
        tasks[0]["objective"] = "利润为100万元"
    elif fault == "depth":
        tasks.extend([task(3, 2), task(4, 3)])
    elif fault == "count":
        tasks.extend(task(i) for i in range(3, 8))
    elif fault == "duplicate":
        tasks.append(task(1))
    else:
        tasks[0]["depends_on"] = [{"cycle": "T2", "self": "T1", "missing": "T3"}[fault]]
    got = only(d, d)
    assert not got.verified and got.status == "error" and not got.planning.plan
    assert got.trace["chat_calls"] == 2 and len(got.planning.errors) == 2


def test_one_repair_and_timeout():
    got = only({"bad": True}, draft())
    assert got.verified and got.planning.calls == 2 and got.planning.tokens == 14
    got = only(TimeoutError())
    assert got.status == "error" and got.planning.calls == 1


def test_doc_scope_and_missing_company():
    got = only(draft(), doc_id="b")
    assert got.status == "missing_documents" and not got.planning.plan
    assert only(doc_id="not-found").planning.calls == 0
    assert only({**draft(), "companies": []}, query="请生成报告").status == "clarify"


def test_partial_catalog():
    data = {**draft(), "companies": ["茅台", "五粮液"]}
    plan = only(data, query="比较茅台和五粮液2024年现金流").planning.plan
    assert plan.document_ids["五粮液"] == []
    assert all(e.company == "贵州茅台" for e in plan.evidence_requirements)
    assert "五粮液" in plan.limitations[-1]


def test_budget():
    data = draft()
    data["tasks"].extend(task(i) for i in range(3, 6))
    query = "比较茅台与中芯合并和母公司口径净利润增长率与现金流"
    ctx = Context.build(query, rules(RouterInput(query, mode="deep")), DOCS)
    with pytest.raises(ValueError, match="16"):
        compile_plan(ctx, Draft.model_validate(data), ["贵州茅台", "中芯国际"], [])


def test_transition_executes_only_once_after_planning_failure():
    deps = services(TimeoutError())
    deps.chat.return_value.chat_tools.return_value = {"content": "DONE"}
    deps.pipeline.return_value.run.side_effect = PipelineError("retrieve", RAGTrace())
    got = SingleAgent(deps).ask(QUERY)
    assert got.trace["execution_backend"] == "react"
    assert got.trace["path"].count("research_plan") == 1
    deps.pipeline.return_value.run.assert_called_once()
    assert not got.verified


def test_chat_fast_skip_planner():
    planner = Mock()
    agent = SingleAgent(Dependencies(Mock(), lambda: SimpleNamespace(
        run=Mock(side_effect=PipelineError("retrieve", RAGTrace()))
    ), planner=planner))
    agent.ask("你好")
    agent.ask("茅台收入是多少")
    planner.assert_not_called()


@pytest.mark.parametrize("metric,supported", [("净现比", True), ("净资产收益率", False)])
def test_aliases_and_ratio_tool(metric, supported):
    d = draft()
    d["tasks"][1]["metrics"] = ["经营活动产生的现金流量净额", metric]
    query = QUERY if metric == "净现比" else QUERY + "与净资产收益率"
    ctx = Context(query, DOCS, ["贵州茅台"], ["2024"], ["合并"], [])
    plan = compile_plan(ctx, Draft.model_validate(d), ["贵州茅台"], [])
    assert plan.tasks[1].metrics == ["经营活动现金流量净额", metric]
    assert ("calculate_financial" in plan.tasks[1].suggested_tools) == supported
    assert plan.evidence_requirements[-1].evidence_type == "disclosure"


def test_disallowed_company_not_sent_to_planner():
    client = Mock()
    client.classify.return_value = json.dumps(draft()), {}
    decision = rules(RouterInput(QUERY, mode="deep"))
    result = Planner(client, DOCS).run(QUERY, decision, "a")
    messages = client.classify.call_args.args[0]
    assert json.loads(messages[1]["content"])["限定文档"] == {"a": DOCS["a"]}
    assert result.plan.document_ids == {"贵州茅台": ["a"]}


@pytest.mark.parametrize("options", [{"mode": "fast"}, {"react": True}])
def test_incompatible_options(options):
    with pytest.raises(ValueError):
        SingleAgent(services()).ask(QUERY, plan_only=True, **options)


def test_report_scope_not_inferred_from_model():
    d = draft()
    d["research_goal"] = "核查合并净利润增长率"
    got = only(d, draft(), query="分析茅台2024年利润增长和现金流")
    assert got.planning.calls == 1
    assert all(e.scope is None for e in got.planning.plan.evidence_requirements)


def test_deep_answer_still_requires_original_citations():
    data = draft()
    data["tasks"][0].update(dimension="现金流", metrics=["经营活动现金流量净额"])
    data["tasks"][1]["metrics"] = ["经营活动现金流量净额"]
    deps = services(data)
    text = "2024年经营活动现金流量净额为120万元。"
    chunk = Chunk(make_chunk_id("a", 0, text), "a", text, 0, len(text), 3)
    doc = IndexedChunk(chunk, DOCS["a"], text)
    query = "综合分析贵州茅台2024年现金流"
    ctx = ExtractiveCompressor([doc]).compress(query, [Hit(chunk, .9, "rerank")])
    pipe = deps.pipeline.return_value
    pipe.k = 5
    pipe.searcher.retriever.settings = Settings()
    pipe.searcher.retriever.by_id = {chunk.chunk_id: doc}
    pipe.retrieve.return_value = ctx, RAGTrace()
    pipe.client.chat.return_value = json.dumps({
        "status": "answered", "claims": [{"text": text, "evidence_ids": ["E1"]}],
        "limitations": [],
    })
    got = SingleAgent(deps).ask(query, reports=False)
    assert got.verified and got.status == "completed"
    assert got.planning.plan.executed and got.trace["execution_backend"] == "executor"
    assert got.citations[0].spans == ctx.evidences[0].spans
    assert len(got.citations) == 1 and got.answer.count("[G1]") == 2
    assert text in got.answer and "尚未撰写完整报告" in got.answer
    assert got.trace["chat_calls"] == 3
    assert got.research.tasks[1]["mode"] == "synthesis"
    assert got.research.summary["usage"]["reused"] == 1
    pipe.retrieve.assert_called_once()
    pipe.run.assert_not_called()
    reporting = services_with_pipe(pipe, data)
    reporting.chat.return_value.generate_text.return_value = "{}"
    current = SingleAgent(reporting).ask(query)
    assert current.verified and current.trace["path"][-2:] == ["write_report", "verify_report"]
    assert current.report["mode"] == "fallback" and "[G1]" in current.answer
    assert current.to_dict()["answer"] == current.answer
    assert "尚未撰写完整报告" in current.research.answer
    assert current.research.summary["limits"]["calls"] == 22
    pipe.client.chat.return_value = pipe.client.chat.return_value.replace("E1", "E999")
    failed = SingleAgent(services_with_pipe(pipe, data)).ask(query)
    assert failed.status == "error" and not failed.verified and not failed.citations
    assert [r["status"] for r in failed.research.tasks] == ["failed", "blocked"]


def services_with_pipe(pipe, data):
    deps = services(data)
    deps.pipeline.return_value = pipe
    return deps
